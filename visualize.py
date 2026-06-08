#!/usr/bin/env python3
"""
visualize.py  --  ParaView pipeline for the lid-driven cavity result
=====================================================================

Loads output/cavity_Re100.vtk and builds a presentation view showing:
  * the vorticity field (diverging colour map) -- reveals the shear layers
  * streamlines that trace the primary central vortex and the secondary
    corner eddies that are the signature of this benchmark
and exports screenshots to output/.

Run headless:
    pvbatch visualize.py

Or inside the ParaView GUI:
    Tools > Python Shell  ->  Run Script...  ->  visualize.py

To just explore by hand: File > Open > output/cavity_Re100.vtk, click Apply,
colour by 'vorticity', then add Filters > Common > Stream Tracer.
"""

import os
from paraview.simple import *

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "output", "cavity_Re100.vtk")
OUT = os.path.join(HERE, "output")

paraview.simple._DisableFirstRenderCameraReset()

cavity = LegacyVTKReader(FileNames=[DATA])
RenameSource("cavity_Re100", cavity)

view = GetActiveViewOrCreate("RenderView")
view.ViewSize = [1100, 1000]
view.Background = [1.0, 1.0, 1.0]
view.OrientationAxesVisibility = 0

# --- vorticity field as the coloured background -------------------------
disp = Show(cavity, view)
disp.Representation = "Surface"
ColorBy(disp, ("POINTS", "vorticity"))
w_lut = GetColorTransferFunction("vorticity")
w_lut.ApplyPreset("Cool to Warm", True)
disp.RescaleTransferFunctionToDataRange(True, False)
# clamp the colour range so the strong wall vorticity doesn't wash out the core
w_lut.RescaleTransferFunction(-5.0, 5.0)
disp.SetScalarBarVisibility(view, True)

# --- streamlines: primary vortex + corner eddies ------------------------
stream = StreamTracer(Input=cavity, SeedType="Point Cloud")
stream.Vectors = ["POINTS", "velocity"]
stream.IntegrationDirection = "BOTH"
stream.MaximumStreamlineLength = 10.0
stream.SeedType.Center = [0.5, 0.5, 0.0]
stream.SeedType.Radius = 0.45
stream.SeedType.NumberOfPoints = 400

tube = Tube(Input=stream)
tube.Radius = 0.0015
sdisp = Show(tube, view)
ColorBy(sdisp, None)               # plain black lines read cleanly on colour
sdisp.AmbientColor = [0.0, 0.0, 0.0]
sdisp.DiffuseColor = [0.0, 0.0, 0.0]

# --- top-down (2D) camera + render --------------------------------------
view.InteractionMode = "2D"
view.CameraParallelProjection = 1
ResetCamera(view)
cam = GetActiveCamera()
cam.SetPosition(0.5, 0.5, 5.0)
cam.SetFocalPoint(0.5, 0.5, 0.0)
cam.SetViewUp(0.0, 1.0, 0.0)
view.CameraParallelScale = 0.6
Render()

SaveScreenshot(os.path.join(OUT, "cavity_streamlines.png"), view,
               ImageResolution=[1100, 1000])

# a second shot: hide streamlines, show only the vorticity field
Hide(tube, view)
Render()
SaveScreenshot(os.path.join(OUT, "cavity_vorticity.png"), view,
               ImageResolution=[1100, 1000])

print("Done. Screenshots in:", OUT)
