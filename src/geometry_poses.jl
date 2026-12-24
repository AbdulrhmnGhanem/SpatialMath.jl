# Methods of the 2D geometry functions for pose types, which are defined later.

Geometry2D.transform(p::Geometry2D.Polygon2, X::SE2) = Geometry2D.transform(p, matrix(X))
Base.:*(X::SE2, p::Geometry2D.Polygon2) = Geometry2D.transform(p, matrix(X))
