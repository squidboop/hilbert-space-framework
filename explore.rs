use std::ops{Add, Sub, Mul, Neg};

// =====================
// LAYER 1: Vector Space (finite or infinite dimension)
// This is the "linear vector space" the paper mentions first.
// =====================

pub trait VectorSpace:
    Sized
    + Clone
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<f64, Output = Self> // salar multiplication (real case for simiplicity)
{
    fn zero() -> Self;
}

// ======================
// LAYER 2: Inner Product Space (Definition 2.1)
// Adds a bilinear form <.,.> with conjugate symmetry
// For real scalars, conjugate = identity, so symmetry suffices.
// =======================
pub trait InnerProductSpace: VectorSpace {
    fn inner(&self, other: &Self) -> f64;

    // Norm induced by inner product: ||x|| = sqrt(<x,x>)
    // Theorem 2.2 says this is automatically a norm
    fn norm(&self) -> f64 {
        self.inner(self).sqrt()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Cn(pub Vec<f64>); // using f64 for real case

impl VectorSpace for Cn {
    fn zero() -> Self { Cn(vec![]) }
}

impl Add for Cn {
    type Output = Cn;
    fn add(self, o: Cn) -> Cn {
        Cn(self.0.iter().zip(o.0.iter()).map(|(a,b)| a+b).collect())
    }
}

impl Sub for Cn {
    type Output = Cn;
    fn sub(self, o: Cn) -> {
        Cn(self.o.iter().zip(o.0.iter()).map(|(a,b)|).collect())
    }
}

impl Neg for Cn {
    type Output = Cn;
    fn neg(self) -> Cn { Cn(self.0.iter().map(|a| -a).collect()) }
}

impl Mul<f64> for Cn {
    type Output = Cn;
    fn mul(self, s: f64) -> Cn { Cn(self.0.iter().map(|a| a*s).collect()) }
}

impl InnerProductSpace for Cn {
    fn inner(&self, other: &Self) -> f64 {
        // <x,y> = sum x_k * cong(y_k); for real, conj is identity
        self.0.iter().zip(other.0.iter()).map(|(a,b)| a*b).sum()
    }
}

// example 2.2
#[derive(Clone, Debug)]
pub struct L2Seq(pub Vec<f64>);

impl InnerProductSpace for L2Seq {
    fn inner(&self, other: &Self) -> f64 {
        self.0.iter().zip(other.0.iter()).map(|(a,b)| a*b).sum()
    }
    // For a true l^2 space we'd also need to enforce sum of squares is finite;
    // // here we assume the Vec is finite so it's trivially in l^2.
    // In a real implementation we'd want `Vec<f64>` sized lazily / a closure.
    // 
}

// example 2.3
pub struct ContinuousFn {
    pub f: Box<dyn Fn(f64) -> f64,
    pub a: f64,
    pub b: f64,
}

impl InnerProductSpace for ContinuousFn {
    fn inner(&self, other: &Self) -> f64 {
        // Numerical integration (Simpson's rule)
        let n = 10_000;
        let h = (self.b - self.a) / n as f64;
        let mut acc = 0.0;
        for i in 0..=n {
            let x = self.a + i as f64 * h;
            let w = if i ==0 || i == n { 1.0 }
                    else i % 2 == 0 { 2.0 }
                    else { 4.0 };
            acc += w * (self.f)(x) * (other.f)(x);
        }
        acc * h / 3.0
    }
}

// 3rd lecture
// Schwar;z Inequality and the Norm
// Theorem 2.1: |⟨x,y⟩| ≤ ||x|| ||y||
fn schwarz_holds<V: InnerProductSpace>(x: &V, y: &V) -> bool {
    x.inner(y).abs() <= x.norm() * y.norm() + 1e-9 // tolerance for float
}
// Schwar'z inequality is the engine behind most Hilbert space results.
// Bessel's inequality (4.1), the Riesz representation theorem (4.2), and
// existence of orthogonal projects all trace back to it. In code terms,
// it's the guarantee that our `inner()` method can't blow up relative to
// our `norm()`.
// theorem 2.2: every inner product space is a normed vector space with
// || x || = sqrt(⟨x,x⟩).

// 1. ||x|| = 0 <> x = 0 - comes directly from axiom(d)
// 2. ||λx|| = |λ| ||x|| -> comes from linearity + conjugate symmetry:
// // ||λx||² = <λx, λx> = λ·conj(λ)·<x,x> = |λ|² ||x||²
// // so ||λx|| = |λ| ||x||

// Triangle Inequality ||x+y|| <= ||x|| + ||y||:
// ||x+y||² = <x+y, x+y>
//          = <x,x> + 2Re<x,y> + <y,y>       [expansion]
//         ≤ <x,x> + 2|<x,y>| + <y,y>         [Re z ≤ |z|]
//         ≤ ||x||² + 2||x||||y|| + ||y||²    [Schwarz!]
//          = (||x|| + ||y||)²

// Critical: the step marked [Schwarz!] is exactly where Schwarz's inequality
// is used. Here:
let inner_xy = x.inner(y); assert!(inner_xy.abs() <= x.norm()*y.norm()); // this is the "glue" that makes triangle inequality true.

// 4th lecture
// Parallelogram law and Pythagorean Formula
// Theorem 2.3: (Parallelogram law): ||x+y||² + ||x-y||² = 2(||x||² + ||y||²)
fn parallelogram_law_holds<V: InnerProductSpace>(x: &V, y: &V) -> bool {
    let lhs = (x.clone()+y.clone()).norm().powi(2) + (x.clone()-y.clone()).norm().powi(2);
    let rhs = 2.0 * (x.norm().powi(2) + y.norm().powi(2));
    (lhs - rhs).abs() < 1e-9
}

// The parallelogram law characterizes norms that come from inner products. if
// our norm doesn't satisfy it (for example, the L^p norm for p ≠ 2), it cannot
// come from an inner product.