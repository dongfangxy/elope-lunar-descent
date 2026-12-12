# Optional context rendering

The reading layout uses a generic robotic lander at a nominal altitude of 186 m above an analytical surface. The terrain is an illustrative field of bowls, raised rims and seeded multiscale relief. The vehicle is a schematic design and the surface does not identify an ELOPE site. Neither the image nor the mesh was used to fit velocities. The data-only version of Figure 1 uses the projection in analysis/source_data/projection.npz.

Generate the terrain and render the view from this directory with Python 3.13, NumPy, SciPy and Blender 5.3. The distributed PNG allows figure compilation without Blender.

~~~text
python -B relief.py
blender --background --factory-startup -t 7 --python-exit-code 1 --python descent.py
~~~

The first command writes surface.npz. The second uses Cycles and writes descent.png. The terrain generator and renderer use the same fixed seed. The scene uses a low directional light, a weaker fill light to approximate surface reflection, a black environment, explicit meshes, physical perspective and procedural surface materials. No generative image model or mission photograph was used.
