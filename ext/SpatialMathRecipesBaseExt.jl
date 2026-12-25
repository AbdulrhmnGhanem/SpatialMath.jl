"""
Plot recipes for poses, loaded together with RecipesBase (and so with Plots.jl).

`plot(X)` draws the coordinate frame of an `SO2`, `SE2`, `SO3` or `SE3`. `plot(Xs)` draws a
vector of poses, with a line joining their origins. The options are

- `poselength = 1`: length of the axes, or one length per axis
- `posecolors = (:red, :green, :blue)`: colour of each axis
- `posename`: name of the frame, or a vector with one name per pose
- `poselabels`: axis labels such as `("X", "Y", "Z")`, `true` for these defaults, or `false`
  for none. Single poses are labelled by default, vectors of poses are not
- `posestep = 1`: draw only every `posestep`-th frame of a vector of poses
- `posedims`: axis limits, as for `expand_dims`

Ordinary attributes also apply, for example `arrow = false`, `markersize = 0` to hide the
origins, and `linecolor` for the line joining them.
"""
module SpatialMathRecipesBaseExt

using RecipesBase: RecipesBase, @recipe, @series
using SpatialMath: AbstractPose, SO2, SO3, expand_dims, frame_axes

"Coordinates of the `i`-th axis of every frame, separated by NaN: one vector per dimension."
function axis_lines(frames, i::Integer, N::Integer)
  return ntuple(N) do d
    return reduce(vcat, [[f.origin[d], f.tips[d, i], NaN] for f in frames])
  end
end

origins(frames, N::Integer) = ntuple(d -> [f.origin[d] for f in frames], N)

"Axis label texts, or `nothing`."
function axis_labels(labels, N::Integer)
  labels === false && return nothing
  labels === true && return ("X", "Y", "Z")[1:N]
  length(labels) ≥ N || throw(DimensionMismatch("poselabels needs $N labels"))
  return labels
end

"One name per pose, `nothing` for poses without a name."
frame_names(::Nothing, n::Integer) = fill(nothing, n)
frame_names(name::Union{AbstractString,Symbol}, n::Integer) = fill(name, n)
function frame_names(names, n::Integer)
  length(names) == n || throw(DimensionMismatch("posename needs $n names"))
  return names
end

"Annotations `(coordinates..., (text, colour))` and padding points for frame names and labels."
function frame_annotations(frames, names, labels, colors, N::Integer)
  annotations = Any[]
  bounds = Vector{Float64}[]
  for (f, name) in zip(frames, names)
    axes = f.tips .- f.origin
    shift = vec(sum(axes; dims = 2))
    if !isnothing(name)
      # just behind the origin, on the side away from all axes
      p = f.origin - shift / 10
      push!(annotations, (p..., string("{", name, "}")))
      push!(bounds, Float64.(f.origin - shift / 5))
    elseif !isnothing(labels)
      # keep axis labels at the origin side clear of the axis spines
      push!(bounds, Float64.(f.origin - shift / 10))
    end
    isnothing(labels) && continue
    for i = 1:N
      p = f.origin + 1.15 * axes[:, i]
      text = isnothing(name) ? string(labels[i]) : string(labels[i], "_", name)
      push!(annotations, (p..., (text, colors[i])))
      push!(bounds, Float64.(f.origin + 1.25 * axes[:, i]))
    end
  end
  return annotations, bounds
end

@recipe function f(X::AbstractPose)
  poselabels --> true
  [X]
end

@recipe function f(
  Xs::AbstractVector{<:AbstractPose{N}};
  poselength = 1,
  posecolors = (:red, :green, :blue),
  posename = nothing,
  poselabels = false,
  posestep = 1,
  posedims = nothing,
) where {N}
  shown = firstindex(Xs):posestep:lastindex(Xs)
  frames = [frame_axes(Xs[k]; length = poselength) for k in shown]
  names = frame_names(posename, length(Xs))[1:posestep:end]
  labels = axis_labels(poselabels, N)

  aspect_ratio --> :equal
  xguide --> "X"
  yguide --> "Y"
  if N == 3
    zguide --> "Z"
    # Plots needs this to accept 3D annotations before it has seen a 3D series.
    projection --> "3d"
  end
  if !isnothing(posedims)
    lims = expand_dims(posedims, N)
    xlims := (lims[1], lims[2])
    ylims := (lims[3], lims[4])
    if N == 3
      zlims := (lims[5], lims[6])
    end
  end

  # The line joining the origins of all poses, including those whose frame is not drawn.
  if length(Xs) > 1 && !(eltype(Xs) <: Union{SO2,SO3})
    @series begin
      seriestype := (N == 3 ? :path3d : :path)
      linecolor --> :gray
      label --> ""
      markershape := :none
      arrow := nothing
      origins([frame_axes(X) for X in Xs], N)
    end
  end

  for i = 1:N
    @series begin
      seriestype := (N == 3 ? :path3d : :path)
      linecolor := posecolors[i]
      label := ""
      markershape := :none
      arrow --> true
      axis_lines(frames, i, N)
    end
  end

  # Plots does not expand axis limits for annotations, which clips labels at the edges.
  mine, bounds = frame_annotations(frames, names, labels, posecolors, N)
  if !isempty(bounds) && isnothing(posedims)
    @series begin
      seriestype := (N == 3 ? :scatter3d : :scatter)
      primary := false
      label := ""
      markersize := 0
      markerstrokewidth := 0
      markeralpha := 0
      ntuple(d -> [b[d] for b in bounds], N)
    end
  end

  # Plots keeps the subplot attributes of the last series only, so annotations go here.
  if !isempty(mine)
    theirs = get(plotattributes, :annotations, [])
    annotations := vcat(theirs isa AbstractVector ? theirs : [theirs], mine)
  end
  seriestype := (N == 3 ? :scatter3d : :scatter)
  markercolor --> :black
  markersize --> 3
  label := ""
  origins(frames, N)
end

end # module
