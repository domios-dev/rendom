# Rules of this project

## The first rule: beautiful, quick to make, quick to draw

Every decision about the engine or a film is held against these three. What spoils one of them has to go.

**The measure is Blender.** The same scene, the same size, the same look to the eye, on the same machine: this engine must be
faster than Blender, in drawing and in the time from an idea to a picture. Where it is not, that is the next thing to work
on. If it cannot be, the engine has no reason to exist. The race and its numbers stand in `docs/measurements-blender.md`;
nobody says "faster than Blender" without a line there.

**Everything solid is a 3D model:** a mesh, parts or pieces, made once and used many times.

A distance function stays in a scene only if

1. it is **measured** faster than the model, with both times written down, or
2. the thing cannot sensibly be modelled: air, fog, smoke, flowing water, one form melting into another.

People, animals, heads, clothes, buildings and stones are never drawn as distance functions: think them up as one if that is
quick, bake them, draw the model. In a scene a distance function is for effects only.

If it slows the scene down it goes, however handy it was to write. As a tool that makes a model it is welcome:
`rendom bake form` once for what keeps its form, with `--frames` one mesh for each picture for what moves.

What follows from it:

- Things that keep their form are baked. Things that stand many times are copies.
- Every hard edge of a model has a bevel: in the form, as a strip on the mesh, or in the normal map. Razor edges catch no light
  and look like plastic. No stars either (fans of thin triangles round one point): light spreads badly over them.
- Editing a scene compiles nothing, unless somebody writes a shader. Baking happens on command only; until then clay and
  raw show the scene at once.
- A change for speed keeps the picture, pixel for pixel, or a person has looked at both and said yes.
- A time counts only if it was measured on a quiet card, old and new by turns.
