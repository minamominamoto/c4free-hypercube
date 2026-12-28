/-
Gregory Fairweather · Regis University.  Arithmetic portion of the Q7 count.
Geometry and the exhaustive counts are separate inputs. An axis contributes
crossing edges and the edges in its two opposite six-dimensional faces.
-/
set_option autoImplicit false
namespace CubeCover
structure Axis where
  n : Nat
  a : Nat
  b : Nat
def Good (x : Axis) := x.a ≤ 132 ∧ x.b ≤ 132 ∧ x.a + x.b + x.n = 304
def Wide (x : Axis) := 130 ≤ x.a ∧ 130 ≤ x.b
def Mark (x y : Axis) :=
  Wide x ∧ (if y.n = 44 then 130 else 131) ≤ max y.a y.b
def Thin (x : Axis) :=
  x.n = 43 ∧ ((x.a = 132 ∧ x.b = 129) ∨ (x.a = 129 ∧ x.b = 132))

theorem support {x y : Axis} (h : Wide x) (hy : Good y) (k : y.n ≤ 44) :
    Mark x y := by
  refine ⟨h, ?_⟩
  unfold Good at hy
  split <;> omega

theorem split43 {x : Axis} (h : Good x) (k : x.n = 43) :
    Wide x ∨ Thin x := by
  unfold Good at h
  unfold Wide Thin
  omega

-- The positions in the ordered list are distinct even if their data coincide.
-- A non-first primary axis below is always tied with the first for minimum.
theorem cover (t s u v w x y : Axis)
    (ht : Good t) (hs : Good s) (hu : Good u) (hv : Good v)
    (ord : t.n ≤ s.n ∧ s.n ≤ u.n ∧ u.n ≤ v.n ∧
           v.n ≤ w.n ∧ w.n ≤ x.n ∧ x.n ≤ y.n)
    (sum : t.n+s.n+u.n+v.n+w.n+x.n+y.n = 304) :
    (40 ≤ t.n ∧ t.n ≤ 43 ∧ s.n ≤ 44) ∧
    (Mark t s ∨
     (t.n = 43 ∧ s.n = 43 ∧ u.n = 43 ∧ v.n = 43 ∧
       (Mark s t ∨ Mark u t ∨ Mark v t ∨ (Thin t ∧ Thin s ∧ Thin u ∧ Thin v)))) := by
  have bounds : 40 ≤ t.n ∧ t.n ≤ 43 ∧ s.n ≤ 44 := by
    unfold Good at ht
    omega
  refine ⟨bounds, ?_⟩
  by_cases m : Wide t
  · exact Or.inl (support m hs bounds.2.2)
  have a : t.n = 43 := by
    unfold Wide at m
    unfold Good at ht
    omega
  have b : s.n = 43 := by omega
  have c : u.n = 43 := by omega
  have d : v.n = 43 := by omega
  refine Or.inr ⟨a,b,c,d,?_⟩
  have k : t.n ≤ 44 := by omega
  rcases split43 hs b with h|h
  · exact Or.inl (support h ht k)
  rcases split43 hu c with j|j
  · exact Or.inr (Or.inl (support j ht k))
  rcases split43 hv d with l|l
  · exact Or.inr (Or.inr (Or.inl (support l ht k)))
  exact Or.inr (Or.inr (Or.inr ⟨(split43 ht a).resolve_left m,h,j,l⟩))

-- Index the disjoint remainder by its multiplicities of marked labellings.
theorem noRemainder (listed missing : List Nat)
    (positive : ∀ n ∈ missing, 0 < n)
    (same : (listed ++ missing).sum = listed.sum) : missing = [] := by
  cases missing with
  | nil => rfl
  | cons a rest =>
    have h := positive a (by simp)
    simp only [List.sum_append, List.sum_cons] at same
    omega
#print axioms cover
#print axioms noRemainder
end CubeCover
