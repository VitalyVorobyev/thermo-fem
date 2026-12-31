//! Quadrature rules with positive weights and interior points.
//!
//! Which rule suits which integral: book chapter "Elements and quadrature".

/// One point of a rule on the reference simplex.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuadraturePoint<const DIM: usize> {
    /// Reference coordinates.
    pub xi: [f64; DIM],
    /// Weight; the weights of a rule sum to the reference measure (1/2 or 1/6).
    pub weight: f64,
}

/// A quadrature rule on the reference simplex.
#[derive(Debug, Clone, Copy)]
pub struct QuadratureRule<const DIM: usize> {
    /// Every polynomial up to this total degree is integrated exactly.
    pub degree: usize,
    /// Points and weights.
    pub points: &'static [QuadraturePoint<DIM>],
}

const fn point<const DIM: usize>(xi: [f64; DIM], weight: f64) -> QuadraturePoint<DIM> {
    QuadraturePoint { xi, weight }
}

/// Triangle, 1 point, degree 1.
pub const TRI_1: QuadratureRule<2> =
    QuadratureRule { degree: 1, points: &[point([0.3333333333333333, 0.3333333333333333], 0.5)] };

/// Triangle, 3 points, degree 2.
pub const TRI_3: QuadratureRule<2> = QuadratureRule {
    degree: 2,
    points: &[
        point([0.16666666666666666, 0.16666666666666666], 0.16666666666666666),
        point([0.6666666666666666, 0.16666666666666666], 0.16666666666666666),
        point([0.16666666666666666, 0.6666666666666666], 0.16666666666666666),
    ],
};

/// Triangle, 7 points, degree 5: `(6 ± √15)/21` with weights `(155 ± √15)/2400`, and the centroid.
pub const TRI_7: QuadratureRule<2> = QuadratureRule {
    degree: 5,
    points: &[
        point([0.3333333333333333, 0.3333333333333333], 0.1125),
        point([0.47014206410511505, 0.05971587178976989], 0.06619707639425308),
        point([0.05971587178976989, 0.47014206410511505], 0.06619707639425308),
        point([0.47014206410511505, 0.47014206410511505], 0.06619707639425308),
        point([0.10128650732345633, 0.10128650732345633], 0.06296959027241358),
        point([0.7974269853530873, 0.10128650732345633], 0.06296959027241358),
        point([0.10128650732345633, 0.7974269853530873], 0.06296959027241358),
    ],
};

/// Tetrahedron, 1 point, degree 1.
pub const TET_1: QuadratureRule<3> =
    QuadratureRule { degree: 1, points: &[point([0.25, 0.25, 0.25], 0.16666666666666666)] };

/// Tetrahedron, 4 points, degree 2: barycentric coordinates `(5 - √5)/20` (three times) and `(5 + 3√5)/20`.
pub const TET_4: QuadratureRule<3> = QuadratureRule {
    degree: 2,
    points: &[
        point([0.1381966011250105, 0.1381966011250105, 0.1381966011250105], 0.041666666666666664),
        point([0.5854101966249685, 0.1381966011250105, 0.1381966011250105], 0.041666666666666664),
        point([0.1381966011250105, 0.5854101966249685, 0.1381966011250105], 0.041666666666666664),
        point([0.1381966011250105, 0.1381966011250105, 0.5854101966249685], 0.041666666666666664),
    ],
};

/// Tetrahedron, 14 points, degree 5.
pub const TET_14: QuadratureRule<3> = QuadratureRule {
    degree: 5,
    points: &[
        point([0.3108859192633006, 0.3108859192633006, 0.06734224221009821], 0.018781320953002643),
        point([0.3108859192633006, 0.06734224221009821, 0.3108859192633006], 0.018781320953002643),
        point([0.06734224221009821, 0.3108859192633006, 0.3108859192633006], 0.018781320953002643),
        point([0.3108859192633006, 0.3108859192633006, 0.3108859192633006], 0.018781320953002643),
        point([0.09273525031089122, 0.09273525031089122, 0.09273525031089122], 0.012248840519393659),
        point([0.7217942490673264, 0.09273525031089122, 0.09273525031089122], 0.012248840519393659),
        point([0.09273525031089122, 0.7217942490673264, 0.09273525031089122], 0.012248840519393659),
        point([0.09273525031089122, 0.09273525031089122, 0.7217942490673264], 0.012248840519393659),
        point([0.45449629587435036, 0.04550370412564965, 0.04550370412564965], 0.007091003462846911),
        point([0.04550370412564965, 0.45449629587435036, 0.04550370412564965], 0.007091003462846911),
        point([0.04550370412564965, 0.04550370412564965, 0.45449629587435036], 0.007091003462846911),
        point([0.45449629587435036, 0.45449629587435036, 0.04550370412564965], 0.007091003462846911),
        point([0.45449629587435036, 0.04550370412564965, 0.45449629587435036], 0.007091003462846911),
        point([0.04550370412564965, 0.45449629587435036, 0.45449629587435036], 0.007091003462846911),
    ],
};
