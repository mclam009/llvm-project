//===- Utils/PTX.h - Helpers for PTX text device images ---------*- C++ -*-===//
//
// The CUDA plugin normally loads cubins (ELF). On macOS the "CUDA driver" is CuMetal, which JIT-compiles PTX text to
// Metal and has no ptxas/nvlink that produce cubins, so the device image is the PTX text emitted by the LTO step of
// clang-nvlink-wrapper (--lto-emit-asm). These helpers recognize such an image, read its `.target sm_XX`, and read the
// initialized globals the runtime needs before launch (the `<kernel>_kernel_environment` structures) from the text;
// they also find its kernels and the variables that list its global constructors and destructors.
//
//===----------------------------------------------------------------------===//

#ifndef OPENMP_LIBOMPTARGET_PLUGINS_NEXTGEN_COMMON_UTILS_PTX_H
#define OPENMP_LIBOMPTARGET_PLUGINS_NEXTGEN_COMMON_UTILS_PTX_H

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace utils {
namespace ptx {

/// How far into a PTX module its `.version` and `.target` directives can be:
/// they follow a few lines of comments.
constexpr size_t HeaderSize = 4096;

/// The operands of the first line of \p Text that is the directive \p Name: a
/// line whose first word, after any spaces or tabs, is \p Name, followed by
/// spaces or tabs and the rest of the line. The first line can be at byte zero.
/// A line in a /* */ comment counts too: the NVPTX backend and nvcc write the
/// directives at the start of their lines, outside comments.
inline std::optional<llvm::StringRef> findDirective(llvm::StringRef Text,
                                                    llvm::StringRef Name) {
  while (!Text.empty()) {
    llvm::StringRef Line;
    std::tie(Line, Text) = Text.split('\n');
    Line = Line.ltrim(" \t");
    if (!Line.consume_front(Name))
      continue;
    llvm::StringRef Operands = Line.ltrim(" \t");
    if (Operands.size() < Line.size())
      return Operands;
  }
  return std::nullopt;
}

/// True if \p Buffer looks like a PTX module: a `.version` directive and a
/// `.target sm_` directive near its start, each on a line of its own. The
/// global handler asks this for every global of every image, so an ELF image (a
/// cubin, an AMDGPU image) is rejected by its magic and only the start of other
/// images is searched.
inline bool isPTX(llvm::StringRef Buffer) {
  if (Buffer.starts_with("\x7f"
                         "ELF"))
    return false;
  llvm::StringRef Head = Buffer.take_front(HeaderSize);
  std::optional<llvm::StringRef> Target = findDirective(Head, ".target");
  return findDirective(Head, ".version") && Target &&
         Target->starts_with("sm_");
}

/// The architecture of a `.target sm_XX[a|f]` directive. The suffix is part of
/// it (NVPTXSubtarget.h): code for sm_90a uses features of exactly that
/// architecture, code for sm_100f features of its family (the same major
/// version), and code without a suffix runs on any later architecture.
struct Target {
  enum Kind { Generic, ArchSpecific, FamilySpecific };
  /// 10 * major + minor: 90 for sm_90a, 100 for sm_100f.
  unsigned SM = 0;
  Kind Class = Generic;
};

/// The architecture of the `.target` directive (sm_80 is 80, generic; sm_90a
/// is 90, architecture-specific), if there is a directive with a valid one.
inline std::optional<Target> getTarget(llvm::StringRef Buffer) {
  std::optional<llvm::StringRef> Operands = findDirective(Buffer, ".target");
  llvm::StringRef Rest = Operands.value_or("");
  if (!Rest.consume_front("sm_"))
    return std::nullopt;
  llvm::StringRef Digits = Rest.take_while(llvm::isDigit);
  Target T;
  if (Digits.getAsInteger(10, T.SM))
    return std::nullopt;
  Rest = Rest.drop_front(Digits.size());
  if (Rest.consume_front("a"))
    T.Class = Target::ArchSpecific;
  else if (Rest.consume_front("f"))
    T.Class = Target::FamilySpecific;
  // The name ends there: a list of further targets, white space or the end.
  if (!Rest.empty() && Rest[0] != ',' && !llvm::isSpace(Rest[0]))
    return std::nullopt;
  return T;
}

/// True if code for \p T runs on a device of compute capability
/// \p Major.\p Minor: a generic target on that architecture and every later
/// one (the driver compiles PTX for the device), an architecture-specific one
/// on that architecture only, a family-specific one on that architecture and
/// the later ones of the same major version. sm_101 is a family of its own, as
/// NVPTXSubtarget::hasPTXWithFamilySMs has it: sm_100f does not run on 10.1,
/// nor sm_101f on 10.3.
inline bool isCompatible(const Target &T, unsigned Major, unsigned Minor) {
  unsigned DeviceSM = Major * 10 + Minor;
  switch (T.Class) {
  case Target::Generic:
    return DeviceSM >= T.SM;
  case Target::ArchSpecific:
    return DeviceSM == T.SM;
  case Target::FamilySpecific:
    if (T.SM == 101 || DeviceSM == 101)
      return DeviceSM == T.SM;
    return Major == T.SM / 10 && DeviceSM >= T.SM;
  }
  return false;
}

/// True if the initializer item \p Item is a device address or a byte of one: `generic(sym)`, `sym`, `sym+8` or the
/// mask `0xFF00(generic(sym))` that the NVPTX backend writes for a pointer in a packed aggregate.
inline bool isAddressItem(llvm::StringRef Item) {
  if (Item.empty())
    return false;
  if (Item.starts_with("0x") || Item.starts_with("0X")) {
    llvm::StringRef Mask = Item.drop_front(2).take_while(llvm::isHexDigit);
    return !Mask.empty() && Item.drop_front(2 + Mask.size()).starts_with("(") && Item.ends_with(")");
  }
  return llvm::isAlpha(Item[0]) || Item[0] == '_' || Item[0] == '$' || Item[0] == '%';
}

/// Read the initialized global `Name` (`.u64`, `.u32`, `.u16`, `.f64`, `.f32` or `.b8` array or scalar, e.g.
/// `.weak .global .align 8 .u64 NAME[5] = {1, 2, 0, generic(sym), generic(sym2)};`) as little-endian bytes. Negative
/// integers are two's complement. Address entries (isAddressItem) are zero: they are device addresses the host copy
/// does not need.
inline std::optional<std::vector<uint8_t>> readGlobal(llvm::StringRef PTX, llvm::StringRef Name) {
  // Find the declaration `<type> Name` followed by `[`, ` =` or `;`.
  size_t Pos = 0;
  while ((Pos = PTX.find(Name, Pos)) != llvm::StringRef::npos) {
    llvm::StringRef After = PTX.drop_front(Pos + Name.size());
    bool NameEnds = !After.empty() && (After[0] == '[' || After[0] == ' ' || After[0] == ';');
    bool NameStarts = Pos > 0 && PTX[Pos - 1] == ' ';
    if (!NameEnds || !NameStarts) {
      Pos += Name.size();
      continue;
    }
    llvm::StringRef Before = PTX.take_front(Pos - 1);
    llvm::StringRef Line = Before.substr(Before.rfind('\n') == llvm::StringRef::npos ? 0 : Before.rfind('\n') + 1);
    size_t ElemSize = 0;
    if (Line.ends_with(".u64") || Line.ends_with(".b64") || Line.ends_with(".s64") || Line.ends_with(".f64"))
      ElemSize = 8;
    else if (Line.ends_with(".u32") || Line.ends_with(".b32") || Line.ends_with(".s32") || Line.ends_with(".f32"))
      ElemSize = 4;
    else if (Line.ends_with(".u16") || Line.ends_with(".b16") || Line.ends_with(".s16"))
      ElemSize = 2;
    else if (Line.ends_with(".u8") || Line.ends_with(".b8") || Line.ends_with(".s8"))
      ElemSize = 1;
    if (!ElemSize || !Line.contains(".global")) {
      Pos += Name.size();
      continue;
    }

    // Element count: `[N]` (absent means one element).
    size_t Count = 1;
    if (After[0] == '[') {
      size_t Close = After.find(']');
      if (Close == llvm::StringRef::npos || After.slice(1, Close).getAsInteger(10, Count))
        return std::nullopt;
      After = After.drop_front(Close + 1);
    }

    std::vector<uint8_t> Bytes(Count * ElemSize, 0);
    size_t Eq = After.find('=');
    size_t Semi = After.find(';');
    if (Eq == llvm::StringRef::npos || Eq > Semi)
      return Bytes; // zero-initialized
    llvm::StringRef Init = After.slice(Eq + 1, Semi).trim();
    if (Init.consume_front("{"))
      Init = Init.take_until([](char C) { return C == '}'; });

    size_t Index = 0;
    while (!Init.empty() && Index < Count) {
      size_t Comma = 0;
      int Depth = 0;
      for (; Comma < Init.size(); ++Comma) {
        if (Init[Comma] == '(')
          ++Depth;
        else if (Init[Comma] == ')')
          --Depth;
        else if (Init[Comma] == ',' && Depth == 0)
          break;
      }
      llvm::StringRef Item = Init.take_front(Comma).trim();
      Init = Comma < Init.size() ? Init.drop_front(Comma + 1) : llvm::StringRef();
      uint64_t Value = 0;
      if (Item.starts_with("0f")) {
        // .f32 bit pattern 0fXXXXXXXX
        if (!Line.ends_with(".f32") || Item.size() != 10 ||
            Item.drop_front(2).getAsInteger(16, Value))
          return std::nullopt;
      } else if (Item.starts_with("0d")) {
        // .f64 bit pattern 0dXXXXXXXXXXXXXXXX
        if (!Line.ends_with(".f64") || Item.size() != 18 ||
            Item.drop_front(2).getAsInteger(16, Value))
          return std::nullopt;
      } else if (isAddressItem(Item)) {
        Value = 0;
      } else if (Item.consume_front("-")) {
        if (Item.getAsInteger(0, Value))
          return std::nullopt;
        Value = -Value;
      } else if (Item.getAsInteger(0, Value)) {
        return std::nullopt;
      }
      for (size_t B = 0; B < ElemSize; ++B)
        Bytes[Index * ElemSize + B] = static_cast<uint8_t>(Value >> (8 * B));
      ++Index;
    }
    return Bytes;
  }
  return std::nullopt;
}

/// True if the module defines the kernel `Name` (`.visible .entry NAME(` or `.weak .entry NAME()`), such as the
/// `nvptx$device$init` that runs the module's global constructors.
inline bool hasEntry(llvm::StringRef PTX, llvm::StringRef Name) {
  size_t Pos = 0;
  while ((Pos = PTX.find(Name, Pos)) != llvm::StringRef::npos) {
    llvm::StringRef After = PTX.drop_front(Pos + Name.size());
    if (PTX.take_front(Pos).ends_with(".entry ") && !After.empty() &&
        (After[0] == '(' || After[0] == ' ' || After[0] == '\n'))
      return true;
    Pos += Name.size();
  }
  return false;
}

/// CuMetal cannot find a kernel whose name starts with "__" (its Metal function is emitted as "cm___..." and the
/// lookup misses it), and every OpenMP kernel is called __omp_offloading_*. The CUDA plugin on macOS therefore hands
/// CuMetal the module with renamedSymbols() and asks for the names renamedSymbol() gives.
constexpr const char *OffloadingPrefix = "__omp_offloading_";

/// True if \p C can continue a PTX identifier ([a-zA-Z0-9_$]), or start one (also %).
inline bool isIdentifierChar(char C) {
  return llvm::isAlnum(C) || C == '_' || C == '$' || C == '%';
}

/// The name under which a module renamed by renamedSymbols() has the symbol \p Name: one leading underscore less if
/// it starts with __omp_offloading_, else \p Name.
inline std::string renamedSymbol(llvm::StringRef Name) {
  if (Name.starts_with(OffloadingPrefix))
    return Name.drop_front(1).str();
  return Name.str();
}

/// The text \p PTX with every identifier that starts with __omp_offloading_ renamed as renamedSymbol() renames it.
/// The prefix inside another identifier (x__omp_offloading_y) is left alone, as renamedSymbol() leaves it.
inline std::string renamedSymbols(llvm::StringRef PTX) {
  llvm::StringRef From(OffloadingPrefix);
  std::string Text;
  Text.reserve(PTX.size());
  size_t Done = 0;
  for (size_t Pos = PTX.find(From); Pos != llvm::StringRef::npos; Pos = PTX.find(From, Pos + From.size())) {
    if (Pos > 0 && isIdentifierChar(PTX[Pos - 1]))
      continue;
    Text.append(PTX.data() + Done, Pos - Done);
    Done = Pos + 1; // drop the first underscore
  }
  Text.append(PTX.data() + Done, PTX.size() - Done);
  return Text;
}

/// The names of the variables that the module defines (`.global` and `.const` declarations, not `.extern` ones) that
/// start with \p Prefix, in the order of their declarations: a PTX image has no symbol table, so the
/// `__init_array_object_*` and `__fini_array_object_*` entries of the global constructors and destructors are found
/// here.
inline std::vector<std::string> getVariableNames(llvm::StringRef PTX, llvm::StringRef Prefix) {
  std::vector<std::string> Names;
  while (!PTX.empty()) {
    llvm::StringRef Line;
    std::tie(Line, PTX) = PTX.split('\n');
    // [.visible|.weak] (.global|.const) [.align N] [.vN] .type NAME[[N]] [= ...];
    llvm::SmallVector<llvm::StringRef, 8> Words;
    llvm::SplitString(Line, Words);
    size_t I = 0;
    while (I < Words.size() && (Words[I] == ".visible" || Words[I] == ".weak"))
      ++I;
    if (I == Words.size() || (Words[I] != ".global" && Words[I] != ".const"))
      continue;
    ++I;
    if (I < Words.size() && Words[I] == ".align")
      I += 2;
    if (I < Words.size() && Words[I].starts_with(".v"))
      ++I;
    if (I + 1 >= Words.size() || !Words[I].starts_with("."))
      continue;
    llvm::StringRef Name = Words[I + 1].take_until([](char C) { return C == '[' || C == ';' || C == '='; });
    if (Name.starts_with(Prefix))
      Names.push_back(Name.str());
  }
  return Names;
}

} // namespace ptx
} // namespace utils

#endif // OPENMP_LIBOMPTARGET_PLUGINS_NEXTGEN_COMMON_UTILS_PTX_H
