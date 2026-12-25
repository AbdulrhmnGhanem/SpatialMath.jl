"""
Bytes that `f(args...)` allocates once it is compiled. It is measured inside a function that is
compiled for the types of `f` and `args`, as Julia 1.10 otherwise counts the box of the result.
"""
@noinline function allocs(f::F, args::Vararg{Any,N}) where {F,N}
  f(args...)
  return @allocated f(args...)
end
