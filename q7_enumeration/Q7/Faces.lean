/-
Gregory Fairweather · Regis University
Counting consequences of the eight-cube and six-cube bounds.
The established edge bounds and the geometric incidence identities
are inputs here, proved or cited in SCOPE.md.
-/
set_option autoImplicit false
namespace OptimalFaces

abbrev Sides := Nat × Nat

def heavy (a : Sides) : Nat :=
  (if 303 ≤ a.1 then 1 else 0) + (if 303 ≤ a.2 then 1 else 0)

def overlap (m : Nat) (a b : Sides) : Prop :=
  ∃ u v w z : Nat, u ≤ 132 ∧ v ≤ 132 ∧ w ≤ 132 ∧ z ≤ 132 ∧
    a.1 + a.2 + b.1 + b.2 = m + u + v + w + z

theorem costly {m : Nat} {a b : Sides} (hm : m ≤ 682)
    (hab : overlap m a b) (ha : 1 < heavy a) : heavy b ≤ 1 := by
  obtain ⟨u,v,w,z,hu,hv,hw,hz,he⟩ := hab
  unfold heavy at *
  split at ha <;> split at ha <;> split <;> split <;> omega

theorem few (l : List Sides) (h : ∀ a ∈ l, heavy a ≤ 1) :
    (l.map heavy).sum ≤ l.length := by
  induction l with
  | nil => simp
  | cons a l ih =>
    have x := h a (by simp)
    have y := ih (fun b hb => h b (by simp [hb]))
    simp only [List.map_cons, List.sum_cons, List.length_cons]
    omega

theorem localCount {m : Nat} (hm : m ≤ 682) (l : List Sides)
    (h : l.Pairwise (overlap m)) : (l.map heavy).sum ≤ l.length + 1 := by
  induction l with
  | nil => simp
  | cons a l ih =>
    obtain ⟨ha,ht⟩ := List.pairwise_cons.mp h
    simp only [List.map_cons, List.sum_cons, List.length_cons]
    by_cases h2 : 1 < heavy a
    · have y := few l fun b hb => costly hm (ha b hb) h2
      have x : heavy a ≤ 2 := by
        unfold heavy
        split <;> split <;> omega
      omega
    · have y := ih ht
      omega

theorem nine {m : Nat} (hm : m ≤ 682) (l : List Sides)
    (len : l.length = 8) (h : l.Pairwise (overlap m)) : (l.map heavy).sum ≤ 9 := by
  have b := localCount hm l h
  omega

theorem globalCount (N F H t : Nat) (ht : 0 < t)
    (allFaces : F * t = 16 * N) (heavyFaces : H * t ≤ 9 * N) :
    16 * H ≤ 9 * F := by
  apply Nat.le_of_mul_le_mul_right _ ht
  rw [Nat.mul_assoc, Nat.mul_assoc, allFaces]
  omega
#print axioms nine
#print axioms globalCount
end OptimalFaces
