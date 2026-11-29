/-
  SixHundredCellPacketLUT.lean
  Pure-Init Zero-Axiom Lean 4.36.0 Formal Contract for the 600-Cell / V720
  64-Byte Packet Layout, (rad << 10) | idx Bit-Packing Bijection, and
  Token-Transposed 60 -> 2 Register Warp-Tiling LUT Bounds.

  Zero external dependencies (Init-only, packages = []), zero sorry/admit/axiom,
  zero native_decide/bv_decide/omega/simp/ac_rfl/unsafe/private, and zero
  Classical.choice / propext / Quot.sound axioms.

  SPDX-License-Identifier: Apache-2.0
-/

namespace SixHundredCellPacketLUT

-- ===========================================================================
-- Exact Silicon Layout & Codebook Constants
-- ===========================================================================

def v120TotalCount : Nat := 120
def v120AntipodalAxes : Nat := 60
def v720UnionCount : Nat := 720

def legacyPacketBits : Nat := 528
def legacyPacketBytes : Nat := 66
def cacheLineBytes : Nat := 64

def v720PacketBits : Nat := 512
def v720PacketBytes : Nat := 64
def v720IndexBits : Nat := 10
def v720RadiusBits : Nat := 6

def warpLanes : Nat := 32
def silikernelsRegCap : Nat := 48
def lutAxisMajorRegs : Nat := 60
def lutTransposedRegs : Nat := 2
def lutPressureFactor : Nat := 30

-- ===========================================================================
-- Pure-Init Structural Bitwise OR & Power-of-2 Pack/Unpack (Zero Axioms)
-- ===========================================================================

def div2 : Nat → Nat
  | 0 => 0
  | 1 => 0
  | n + 2 => div2 n + 1

def mod2 : Nat → Nat
  | 0 => 0
  | 1 => 1
  | n + 2 => mod2 n

def divPow2 : Nat → Nat → Nat
  | 0, x => x
  | k + 1, x => divPow2 k (div2 x)

def modPow2 : Nat → Nat → Nat
  | 0, _ => 0
  | k + 1, x => mod2 x + 2 * modPow2 k (div2 x)

def natBitOrAux : Nat → Nat → Nat → Nat
  | 0, _, _ => 0
  | fuel + 1, a, b =>
    let ba := mod2 a
    let bb := mod2 b
    (ba + bb - ba * bb) + 2 * natBitOrAux fuel (div2 a) (div2 b)

def natBitOr16 (a b : Nat) : Nat :=
  natBitOrAux 16 a b

def packV720Word (idx rad : Nat) : Nat :=
  idx + 1024 * rad

def unpackV720Idx (w : Nat) : Nat :=
  modPow2 10 w

def unpackV720Rad (w : Nat) : Nat :=
  divPow2 10 w

-- ===========================================================================
-- Constructive Zero-Axiom Natural Arithmetic Helpers
-- ===========================================================================

namespace NatArith

theorem add_left_comm (a b c : Nat) : a + (b + c) = b + (a + c) := by
  rw [← Nat.add_assoc, Nat.add_comm a b, Nat.add_assoc]

theorem add_4 (a b c d : Nat) : (a + b) + (c + d) = (a + c) + (b + d) := by
  rw [Nat.add_assoc, add_left_comm b c d, ← Nat.add_assoc]

theorem add_mul (a b c : Nat) : (a + b) * c = a * c + b * c := by
  induction c with
  | zero => rfl
  | succ k ih =>
    change (a + b) * k + (a + b) = (a * k + a) + (b * k + b)
    rw [ih, Nat.add_assoc (a * k) (b * k) (a + b), add_left_comm (b * k) a b,
        ← Nat.add_assoc (a * k) a (b * k + b)]

theorem add_right_cancel {a b k : Nat} (h : a + k = b + k) : a = b := by
  induction k with
  | zero => exact h
  | succ _ ih => exact ih (Nat.succ.inj h)

theorem exists_add_of_le {a b : Nat} (h : a ≤ b) : ∃ k : Nat, b = a + k := by
  induction h with
  | refl => exact ⟨0, rfl⟩
  | step _ ih =>
    rcases ih with ⟨k, hk⟩
    rename_i m _
    refine ⟨k + 1, ?_⟩
    change m + 1 = a + (k + 1)
    rw [hk, Nat.add_assoc]

theorem add_lt_add_left {a b : Nat} (h : a < b) (c : Nat) : c + a < c + b := by
  rcases exists_add_of_le h with ⟨k, hk⟩
  rw [hk]
  change (c + a) + 1 ≤ c + ((a + 1) + k)
  rw [← Nat.add_assoc c (a + 1) k, ← Nat.add_assoc c a 1]
  exact Nat.le_add_right (c + a + 1) k

theorem add_lt_add_right {a b : Nat} (h : a < b) (c : Nat) : a + c < b + c := by
  rw [Nat.add_comm a c, Nat.add_comm b c]
  exact add_lt_add_left h c

theorem mul_le_mul_left {a b : Nat} (h : a ≤ b) (c : Nat) : c * a ≤ c * b := by
  rcases exists_add_of_le h with ⟨k, hk⟩
  rw [hk, Nat.mul_add]
  exact Nat.le_add_right (c * a) (c * k)

theorem mul_le_mul_right {a b : Nat} (h : a ≤ b) (c : Nat) : a * c ≤ b * c := by
  rw [Nat.mul_comm a c, Nat.mul_comm b c]
  exact mul_le_mul_left h c

theorem mul_assoc (a b c : Nat) : (a * b) * c = a * (b * c) := by
  induction c with
  | zero => rfl
  | succ k ih =>
    change (a * b) * k + a * b = a * (b * k + b)
    rw [ih, Nat.mul_add]

theorem mod2_lt : ∀ n : Nat, mod2 n < 2
  | 0 => Nat.zero_lt_succ 1
  | 1 => Nat.le_refl 2
  | n + 2 => mod2_lt n

theorem mod2_add_div2 : ∀ n : Nat, mod2 n + 2 * div2 n = n
  | 0 => rfl
  | 1 => rfl
  | n + 2 => by
    change mod2 n + 2 * (div2 n + 1) = n + 2
    rw [Nat.mul_add, ← Nat.add_assoc, mod2_add_div2 n]

theorem mod2_add_mul2 : ∀ (x a : Nat), mod2 (x + 2 * a) = mod2 x
  | x, 0 => by rw [Nat.mul_zero, Nat.add_zero]
  | x, a + 1 => by
    have h : x + 2 * (a + 1) = (x + 2 * a) + 2 := by
      rw [Nat.mul_add, ← Nat.add_assoc]
    rw [h]
    exact mod2_add_mul2 x a

theorem div2_add_mul2 : ∀ (x a : Nat), div2 (x + 2 * a) = div2 x + a
  | x, 0 => by rw [Nat.mul_zero, Nat.add_zero, Nat.add_zero]
  | x, a + 1 => by
    have h : x + 2 * (a + 1) = (x + 2 * a) + 2 := by
      rw [Nat.mul_add, ← Nat.add_assoc]
    rw [h]
    change div2 (x + 2 * a) + 1 = div2 x + (a + 1)
    rw [div2_add_mul2 x a, Nat.add_assoc]

theorem mod2_mul2 (a : Nat) : mod2 (2 * a) = 0 := by
  have h := mod2_add_mul2 0 a
  rw [Nat.zero_add] at h
  exact h

theorem div2_mul2 (a : Nat) : div2 (2 * a) = a := by
  have h := div2_add_mul2 0 a
  rw [Nat.zero_add] at h
  change div2 (2 * a) = 0 + a at h
  rw [Nat.zero_add] at h
  exact h

theorem bit_or_zero_left (b : Nat) : (0 + mod2 b - 0 * mod2 b) = mod2 b := by
  rw [Nat.zero_add, Nat.zero_mul, Nat.sub_zero]

theorem bit_or_zero_right (a : Nat) : (mod2 a + 0 - mod2 a * 0) = mod2 a := by
  rw [Nat.add_zero, Nat.mul_zero, Nat.sub_zero]

theorem div2_lt_of_lt_mul2 {n b : Nat} (h : n < 2 * b) : div2 n < b := by
  have hle_div : 2 * div2 n ≤ n := by
    have h1 : 2 * div2 n ≤ mod2 n + 2 * div2 n := Nat.le_add_left (2 * div2 n) (mod2 n)
    rw [mod2_add_div2 n] at h1
    exact h1
  rcases Nat.le_total b (div2 n) with hge | hle
  · exfalso
    have h1 : 2 * b ≤ 2 * div2 n := mul_le_mul_left hge 2
    exact Nat.not_lt_of_ge (Nat.le_trans h1 hle_div) h
  · rcases Nat.eq_or_lt_of_le hle with heq | hlt
    · exfalso
      rw [heq] at hle_div
      exact Nat.not_lt_of_ge hle_div h
    · exact hlt

theorem pow2_succ (k : Nat) : 2 ^ (k + 1) = 2 * 2 ^ k := by
  change 2 ^ k * 2 = 2 * 2 ^ k
  exact Nat.mul_comm (2 ^ k) 2

theorem modPow2_add_divPow2 : ∀ (k w : Nat), modPow2 k w + 2 ^ k * divPow2 k w = w
  | 0, w => by
    change 0 + 1 * w = w
    rw [Nat.zero_add, Nat.one_mul]
  | k + 1, w => by
    change (mod2 w + 2 * modPow2 k (div2 w)) + 2 ^ (k + 1) * divPow2 k (div2 w) = w
    rw [pow2_succ k, mul_assoc 2 (2 ^ k) (divPow2 k (div2 w)), Nat.add_assoc, ← Nat.mul_add]
    rw [modPow2_add_divPow2 k (div2 w)]
    exact mod2_add_div2 w

theorem modPow2_lt : ∀ (k w : Nat), modPow2 k w < 2 ^ k
  | 0, _ => Nat.zero_lt_succ 0
  | k + 1, w => by
    change mod2 w + 2 * modPow2 k (div2 w) < 2 ^ (k + 1)
    rw [pow2_succ k]
    have hm : mod2 w < 2 := mod2_lt w
    have hr : modPow2 k (div2 w) < 2 ^ k := modPow2_lt k (div2 w)
    have hle : modPow2 k (div2 w) + 1 ≤ 2 ^ k := hr
    have h1 : mod2 w + 2 * modPow2 k (div2 w) < 2 + 2 * modPow2 k (div2 w) :=
      add_lt_add_right hm (2 * modPow2 k (div2 w))
    have h2 : 2 + 2 * modPow2 k (div2 w) = 2 * (modPow2 k (div2 w) + 1) := by
      rw [Nat.mul_add, Nat.mul_one, Nat.add_comm]
    rw [h2] at h1
    exact Nat.lt_of_lt_of_le h1 (mul_le_mul_left hle 2)

theorem modPow2_eq_of_lt : ∀ (k x : Nat), x < 2 ^ k → modPow2 k x = x
  | 0, x, hx => by
    cases x with
    | zero => rfl
    | succ m =>
      exfalso
      exact Nat.not_lt_of_ge (Nat.le_add_left 1 m) hx
  | k + 1, x, hx => by
    change mod2 x + 2 * modPow2 k (div2 x) = x
    rw [pow2_succ k] at hx
    have hlt : div2 x < 2 ^ k := div2_lt_of_lt_mul2 hx
    rw [modPow2_eq_of_lt k (div2 x) hlt]
    exact mod2_add_div2 x

theorem divPow2_eq_zero_of_lt : ∀ (k x : Nat), x < 2 ^ k → divPow2 k x = 0
  | 0, x, hx => by
    cases x with
    | zero => rfl
    | succ m =>
      exfalso
      exact Nat.not_lt_of_ge (Nat.le_add_left 1 m) hx
  | k + 1, x, hx => by
    change divPow2 k (div2 x) = 0
    rw [pow2_succ k] at hx
    exact divPow2_eq_zero_of_lt k (div2 x) (div2_lt_of_lt_mul2 hx)

theorem modPow2_add_mul_pow2 : ∀ (k x r : Nat), modPow2 k (x + 2 ^ k * r) = modPow2 k x
  | 0, _, _ => rfl
  | k + 1, x, r => by
    change mod2 (x + 2 ^ (k + 1) * r) + 2 * modPow2 k (div2 (x + 2 ^ (k + 1) * r)) =
           mod2 x + 2 * modPow2 k (div2 x)
    rw [pow2_succ k, mul_assoc 2 (2 ^ k) r, mod2_add_mul2 x (2 ^ k * r), div2_add_mul2 x (2 ^ k * r)]
    rw [modPow2_add_mul_pow2 k (div2 x) r]

theorem divPow2_add_mul_pow2 : ∀ (k x r : Nat), divPow2 k (x + 2 ^ k * r) = divPow2 k x + r
  | 0, x, r => by
    change x + 1 * r = x + r
    rw [Nat.one_mul]
  | k + 1, x, r => by
    change divPow2 k (div2 (x + 2 ^ (k + 1) * r)) = divPow2 k (div2 x) + r
    rw [pow2_succ k, mul_assoc 2 (2 ^ k) r, div2_add_mul2 x (2 ^ k * r)]
    exact divPow2_add_mul_pow2 k (div2 x) r

theorem natBitOrAux_zero_right : ∀ (fuel x : Nat), x < 2 ^ fuel → natBitOrAux fuel x 0 = x
  | 0, x, hx => by
    cases x with
    | zero => rfl
    | succ m =>
      exfalso
      exact Nat.not_lt_of_ge (Nat.le_add_left 1 m) hx
  | fuel + 1, x, hx => by
    change (mod2 x + mod2 0 - mod2 x * mod2 0) + 2 * natBitOrAux fuel (div2 x) (div2 0) = x
    have hz : mod2 0 = 0 := rfl
    have hdz : div2 0 = 0 := rfl
    rw [hz, hdz, bit_or_zero_right]
    rw [pow2_succ fuel] at hx
    have hlt : div2 x < 2 ^ fuel := div2_lt_of_lt_mul2 hx
    rw [natBitOrAux_zero_right fuel (div2 x) hlt]
    exact mod2_add_div2 x

theorem natBitOrAux_shift :
    ∀ (k rem rad idx : Nat), idx < 2 ^ k → rad < 2 ^ rem →
      natBitOrAux (rem + k) (2 ^ k * rad) idx = idx + 2 ^ k * rad
  | 0, rem, rad, idx, hidx, hrad => by
    have h0 : idx = 0 := by
      cases idx with
      | zero => rfl
      | succ m =>
        exfalso
        exact Nat.not_lt_of_ge (Nat.le_add_left 1 m) hidx
    rw [h0, Nat.add_zero, Nat.pow_zero, Nat.one_mul, Nat.zero_add]
    exact natBitOrAux_zero_right rem rad hrad
  | k + 1, rem, rad, idx, hidx, hrad => by
    have hfuel : rem + (k + 1) = (rem + k) + 1 := rfl
    rw [hfuel]
    change (mod2 (2 ^ (k + 1) * rad) + mod2 idx - mod2 (2 ^ (k + 1) * rad) * mod2 idx)
           + 2 * natBitOrAux (rem + k) (div2 (2 ^ (k + 1) * rad)) (div2 idx)
           = idx + 2 ^ (k + 1) * rad
    rw [pow2_succ k, mul_assoc 2 (2 ^ k) rad]
    rw [mod2_mul2 (2 ^ k * rad), div2_mul2 (2 ^ k * rad), bit_or_zero_left]
    rw [pow2_succ k] at hidx
    have hlt : div2 idx < 2 ^ k := div2_lt_of_lt_mul2 hidx
    rw [natBitOrAux_shift k rem rad (div2 idx) hlt hrad]
    rw [Nat.mul_add, ← Nat.add_assoc, mod2_add_div2 idx]

theorem shift_left_eq_mul_pow2 : ∀ (k a : Nat), a <<< k = a * 2 ^ k
  | 0, a => by
    change a = a * 1
    rw [Nat.mul_one]
  | k + 1, a => by
    have hstep : a <<< (k + 1) = (2 * a) <<< k := by
      change Nat.shiftLeft a (k + 1) = Nat.shiftLeft (2 * a) k
      rfl
    rw [hstep, shift_left_eq_mul_pow2 k (2 * a)]
    rw [pow2_succ k, Nat.mul_comm 2 a, mul_assoc a 2 (2 ^ k)]

end NatArith

-- ===========================================================================
-- Contract Theorems (6 Pure-Init Zero-Axiom Theorems)
-- ===========================================================================

-- Theorem 1: 66-byte legacy packet cache-line misalignment obstruction
theorem legacy_66b_cacheline_misalignment_obstruction :
    16 + 32 * 4 + 32 * 12 = legacyPacketBits ∧
    legacyPacketBits = legacyPacketBytes * 8 ∧
    legacyPacketBytes % cacheLineBytes = 2 ∧
    legacyPacketBytes % cacheLineBytes ≠ 0 ∧
    (legacyPacketBytes + cacheLineBytes - 1) / cacheLineBytes = 2 ∧
    ([1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31].all
      (fun k => (legacyPacketBytes * k) % cacheLineBytes != 0)) = true ∧
    (legacyPacketBytes * 32) % cacheLineBytes = 0 := by
  refine ⟨rfl, rfl, rfl, ?_, rfl, rfl, rfl⟩
  intro h
  cases h

-- Theorem 2: V720 32 x uint16_t = 64-byte exact cache-line alignment & 4x 32k KV VRAM identities
theorem v720_uint16_64b_exact_cacheline_alignment_and_vram_4x :
    32 * (v720IndexBits + v720RadiusBits) = v720PacketBits ∧
    v720PacketBits = v720PacketBytes * 8 ∧
    v720PacketBytes % cacheLineBytes = 0 ∧
    (v720PacketBytes + cacheLineBytes - 1) / cacheLineBytes = 1 ∧
    v720PacketBits / 128 = 4 ∧
    128 * 16 = 4 * v720PacketBits ∧
    v720UnionCount ≤ 2 ^ v720IndexBits ∧
    32 * 2 * 8 * 32768 * 256 = 4 * 1073741824 ∧
    32 * 2 * 8 * 32768 * v720PacketBytes = 1 * 1073741824 ∧
    36 * 2 * 2 * 32768 * 256 = 1152 * 1048576 ∧
    36 * 2 * 2 * 32768 * v720PacketBytes = 288 * 1048576 := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, ?_, rfl, rfl, rfl, rfl⟩
  exact Nat.le_add_right 720 304

-- Theorem 3: 60-axis warp-shuffle LUT axis-major spill (60 > 48) vs token-transposed tiling (2 regs/lane, 30x cut)
theorem lut60_axis_major_spill_vs_token_transposed_30x_register_bound :
    warpLanes * v120AntipodalAxes = 1920 ∧
    1920 * 4 = 7680 ∧
    silikernelsRegCap < lutAxisMajorRegs ∧
    lutAxisMajorRegs - silikernelsRegCap = 12 ∧
    (v120AntipodalAxes + warpLanes - 1) / warpLanes = lutTransposedRegs ∧
    1 * warpLanes < v120AntipodalAxes ∧
    v120AntipodalAxes ≤ lutTransposedRegs * warpLanes ∧
    lutAxisMajorRegs = lutPressureFactor * lutTransposedRegs ∧
    lutTransposedRegs ≤ silikernelsRegCap ∧
    (∀ (axes width q r : Nat), 0 < width → axes ≤ 2 * width →
      axes + width - 1 = q * width + r → q ≤ 2) := by
  refine ⟨rfl, rfl, Nat.le_add_right 49 11, rfl, rfl, Nat.le_add_right 33 27,
          Nat.le_add_right 60 4, rfl, Nat.le_add_right 2 46, ?_⟩
  intro axes width q r hw hle hdiv
  cases width with
  | zero => cases hw
  | succ w =>
    have hnum : axes + (w + 1) - 1 = axes + w := by
      rw [← Nat.add_assoc]
      rfl
    rw [hnum] at hdiv
    have hbound : axes + w < 3 * (w + 1) := by
      have h1 : axes + w ≤ 2 * (w + 1) + w := Nat.add_le_add_right hle w
      have h2 : (2 * (w + 1) + w) + 1 = 3 * (w + 1) := by
        rw [Nat.add_assoc, Nat.mul_add, Nat.mul_add]
        change (2 * w + 2) + (w + 1) = 3 * w + 3
        rw [NatArith.add_4]
        have h3w : 2 * w + w = 3 * w := by
          have h1s : 3 * w = (2 + 1) * w := rfl
          rw [h1s, NatArith.add_mul, Nat.one_mul]
        rw [h3w]
      have hlt : 2 * (w + 1) + w < 3 * (w + 1) := by
        change (2 * (w + 1) + w) + 1 ≤ 3 * (w + 1)
        rw [h2]
        exact Nat.le_refl _
      exact Nat.lt_of_le_of_lt h1 hlt
    rcases Nat.le_total 3 q with hge | hle3
    · exfalso
      have hm : 3 * (w + 1) ≤ q * (w + 1) := NatArith.mul_le_mul_right hge (w + 1)
      have hd : q * (w + 1) ≤ axes + w := by
        rw [hdiv]
        exact Nat.le_add_right (q * (w + 1)) r
      exact Nat.not_lt_of_ge (Nat.le_trans hm hd) hbound
    · rcases Nat.eq_or_lt_of_le hle3 with heq | hstrict
      · exfalso
        have hm : 3 * (w + 1) ≤ q * (w + 1) := by rw [← heq]; exact Nat.le_refl _
        have hd : q * (w + 1) ≤ axes + w := by
          rw [hdiv]
          exact Nat.le_add_right (q * (w + 1)) r
        exact Nat.not_lt_of_ge (Nat.le_trans hm hd) hbound
      · exact Nat.le_of_lt_succ hstrict

-- Theorem 4: Universal V720 uint16_t bit-packing injectivity, bounds, & boundary round-trip
theorem v720_codebook_bit_packing_injective_and_bounds
    (idx1 rad1 idx2 rad2 : Nat)
    (hidx1 : idx1 < 1024) (hrad1 : rad1 < 64)
    (hidx2 : idx2 < 1024) (hrad2 : rad2 < 64) :
    packV720Word idx1 rad1 < 65536 ∧
    packV720Word idx2 rad2 < 65536 ∧
    (packV720Word idx1 rad1 = packV720Word idx2 rad2 → idx1 = idx2 ∧ rad1 = rad2) ∧
    (packV720Word 719 63) % 1024 = 719 ∧
    (packV720Word 719 63) / 1024 = 63 ∧
    natBitOr16 (63 <<< 10) 719 = packV720Word 719 63 := by
  unfold packV720Word
  refine ⟨?_, ?_, ?_, rfl, rfl, ?_⟩
  · have hrad_le : rad1 ≤ 63 := Nat.le_of_lt_succ hrad1
    have hm : 1024 * rad1 ≤ 1024 * 63 := NatArith.mul_le_mul_left hrad_le 1024
    exact Nat.lt_of_lt_of_le (NatArith.add_lt_add_right hidx1 (1024 * rad1))
                             (Nat.add_le_add_left hm 1024)
  · have hrad_le : rad2 ≤ 63 := Nat.le_of_lt_succ hrad2
    have hm : 1024 * rad2 ≤ 1024 * 63 := NatArith.mul_le_mul_left hrad_le 1024
    exact Nat.lt_of_lt_of_le (NatArith.add_lt_add_right hidx2 (1024 * rad2))
                             (Nat.add_le_add_left hm 1024)
  · intro heq
    have hrad : rad1 = rad2 := by
      rcases Nat.le_total rad1 rad2 with h12 | h21
      · rcases NatArith.exists_add_of_le h12 with ⟨k, hk⟩
        cases k with
        | zero => rw [hk, Nat.add_zero]
        | succ m =>
          exfalso
          rw [hk, Nat.mul_add] at heq
          have h1 : idx1 + 1024 * rad1 = (idx2 + 1024 * (m + 1)) + 1024 * rad1 := by
            rw [heq, Nat.add_assoc, Nat.add_comm (1024 * rad1) (1024 * (m + 1)), ← Nat.add_assoc]
          have hidx_eq : idx1 = idx2 + 1024 * (m + 1) := NatArith.add_right_cancel h1
          have hge1024 : 1024 ≤ idx1 := by
            rw [hidx_eq]
            have hm1 : 1024 ≤ 1024 * (m + 1) := by
              change 1024 ≤ 1024 * m + 1024
              exact Nat.le_add_left 1024 (1024 * m)
            exact Nat.le_trans hm1 (Nat.le_add_left (1024 * (m + 1)) idx2)
          exact Nat.not_lt_of_ge hge1024 hidx1
      · rcases NatArith.exists_add_of_le h21 with ⟨k, hk⟩
        cases k with
        | zero => rw [hk, Nat.add_zero]
        | succ m =>
          exfalso
          rw [hk, Nat.mul_add] at heq
          have h1 : (idx1 + 1024 * (m + 1)) + 1024 * rad2 = idx2 + 1024 * rad2 := by
            rw [← heq, Nat.add_assoc, Nat.add_comm (1024 * rad2) (1024 * (m + 1)), ← Nat.add_assoc]
          have hidx_eq : idx1 + 1024 * (m + 1) = idx2 := NatArith.add_right_cancel h1
          have hge1024 : 1024 ≤ idx2 := by
            rw [← hidx_eq]
            have hm1 : 1024 ≤ 1024 * (m + 1) := by
              change 1024 ≤ 1024 * m + 1024
              exact Nat.le_add_left 1024 (1024 * m)
            exact Nat.le_trans hm1 (Nat.le_add_left (1024 * (m + 1)) idx1)
          exact Nat.not_lt_of_ge hge1024 hidx2
    rw [hrad] at heq
    exact ⟨NatArith.add_right_cancel heq, hrad⟩
  · unfold natBitOr16
    rw [NatArith.shift_left_eq_mul_pow2 10 63, Nat.mul_comm 63 (2 ^ 10)]
    exact NatArith.natBitOrAux_shift 10 6 63 719 (Nat.le_add_right 720 304) (Nat.le_refl 64)

-- Theorem 5: Universal uint16_t pack/unpack two-sided bijection over [0,1024) x [0,64) <-> [0,65536)
theorem v720_uint16_pack_unpack_bijection :
    (∀ (idx rad : Nat), idx < 1024 →
      unpackV720Idx (packV720Word idx rad) = idx ∧
      unpackV720Rad (packV720Word idx rad) = rad) ∧
    (∀ (w : Nat), w < 65536 →
      unpackV720Idx w < 1024 ∧
      unpackV720Rad w < 64 ∧
      packV720Word (unpackV720Idx w) (unpackV720Rad w) = w) := by
  refine ⟨?_, ?_⟩
  · intro idx rad hidx
    unfold packV720Word unpackV720Idx unpackV720Rad
    have hp : (1024 : Nat) = 2 ^ 10 := rfl
    refine ⟨?_, ?_⟩
    · rw [hp, NatArith.modPow2_add_mul_pow2 10 idx rad]
      exact NatArith.modPow2_eq_of_lt 10 idx hidx
    · rw [hp, NatArith.divPow2_add_mul_pow2 10 idx rad]
      rw [NatArith.divPow2_eq_zero_of_lt 10 idx hidx, Nat.zero_add]
  · intro w hw
    unfold packV720Word unpackV720Idx unpackV720Rad
    have hsplit : modPow2 10 w + 1024 * divPow2 10 w = w := NatArith.modPow2_add_divPow2 10 w
    have hle_div : 1024 * divPow2 10 w ≤ w := by
      have h1 : 1024 * divPow2 10 w ≤ modPow2 10 w + 1024 * divPow2 10 w :=
        Nat.le_add_left (1024 * divPow2 10 w) (modPow2 10 w)
      rw [hsplit] at h1
      exact h1
    refine ⟨NatArith.modPow2_lt 10 w, ?_, hsplit⟩
    rcases Nat.le_total 64 (divPow2 10 w) with hge | hle
    · exfalso
      have h1 : 1024 * 64 ≤ 1024 * divPow2 10 w := NatArith.mul_le_mul_left hge 1024
      exact Nat.not_lt_of_ge (Nat.le_trans h1 hle_div) hw
    · rcases Nat.eq_or_lt_of_le hle with heq | hlt
      · exfalso
        rw [heq] at hle_div
        exact Nat.not_lt_of_ge hle_div hw
      · exact hlt

-- Theorem 6: Universal bitwise (rad <<< 10) | idx == idx + 1024 * rad equivalence for all 65,536 words
theorem v720_bit_or_equals_linear_pack
    (idx rad : Nat) (hidx : idx < 1024) (hrad : rad < 64) :
    natBitOr16 (rad <<< 10) idx = packV720Word idx rad := by
  unfold natBitOr16 packV720Word
  rw [NatArith.shift_left_eq_mul_pow2 10 rad, Nat.mul_comm rad (2 ^ 10)]
  exact NatArith.natBitOrAux_shift 10 6 rad idx hidx hrad

end SixHundredCellPacketLUT
