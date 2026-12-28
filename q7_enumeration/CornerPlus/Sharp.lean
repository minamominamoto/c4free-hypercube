/- Gregory Fairweather · Regis University. A witness with exactly three exceptional directions.
   Bits from the most significant end of the word list forward edges by direction,
   then by the lower endpoint with that bit deleted. The word is row 18 of Q7.txt.
   Endpoint and square tests adapted from the earlier OneMove.lean. -/
namespace Sharp
set_option maxRecDepth 12000
set_option maxHeartbeats 16000000

def slot (x j : Nat) := 64*j + x % (2^j) + (x / 2^(j+1))*2^j
def bit (x j : Nat) := 1 <<< (447 - slot x j)
def edge (g x j : Nat) : Bool := (g &&& bit x j) != 0
def cardinal (g : Nat) := ((List.range 448).filter fun k => (g &&& (1 <<< k)) != 0).length

-- A square has a unique corner where both of its variable bits are zero.
def clear (g : Nat) : Bool :=
  (List.range 7).all fun j => (List.range j).all fun i =>
    (List.range 128).all fun x =>
      (x &&& (2^i + 2^j)) != 0 ||
      !(edge g x i && edge g x j && edge g (x+2^i) j && edge g (x+2^j) i)

def exampleWord : Nat := 0x96697e7e7e7e6996cff0e7e7dbdbf08ff3ccdbdbe7e7ccb3cff0e7e7dbdbf08f3fff699696697fff3ee9977f6bbf7dd63dd66bbf977f7ee9

def countAxis (g j : Nat) : Nat :=
  ((List.range 128).filter fun x => (x &&& 2^j) == 0 && edge g x j).length

def side (g j b : Nat) : Nat :=
  ((List.range 7).map fun k =>
    if k == j then 0 else ((List.range 128).filter fun x =>
      (x &&& 2^k) == 0 && (x >>> j) % 2 == b && edge g x k).length).sum

def exceptional (g : Nat) := (List.range 7).filter fun j =>
  countAxis g j == 43 && max (side g j 0) (side g j 1) == 132

theorem attained : cardinal exampleWord = 304 ∧ clear exampleWord = true ∧
    exceptional exampleWord = [1, 2, 3] := by decide +kernel
#print axioms attained
end Sharp
