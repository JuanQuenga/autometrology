"""Run in a fresh Python process with bpy. Scene dimensions are meters."""

import numpy as np
from PIL import Image

from .polar import sample


def redistort(im, c):
    y, x = np.indices(c.size[::-1])
    xy = (c.rays(np.stack([x, y], -1)) @ c.R.T)[..., :2]
    return Image.fromarray(sample(im, xy * c.scale + c.center))


def render(mesh, c, out, rig):
    cards = rig.get("cards", [[0, -2, 4]])
    if not cards or (len(cards) > 1 and "{i}" not in str(out)):
        raise ValueError(
            "Supply at least one card and use {i} in output for multiple frames"
        )
    if not str(out).lower().endswith(".png"):
        raise ValueError("Render output must end in .png")
    try:
        import bpy
        from mathutils import Matrix, Vector
    except ImportError:
        raise RuntimeError(
            "Install autometrology[blender] with a bpy-compatible Python"
        ) from None
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = rig.get("samples", 32)
    scene.render.threads_mode = "FIXED"
    scene.render.threads = rig.get("threads", 2)
    scene.world = bpy.data.worlds.new("World")
    scene.world.use_nodes = True
    nt = scene.world.node_tree
    bg = nt.nodes.get("Background")
    bg.inputs[0].default_value = (0, 0, 0, 1)
    if rig.get("hdri"):
        env = nt.nodes.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(rig["hdri"])
        nt.links.new(env.outputs[0], bg.inputs[0])

    def material(color):
        m = bpy.data.materials.new("Finish")
        m.use_nodes = True
        shader = m.node_tree.nodes.get("Principled BSDF")
        shader.inputs["Base Color"].default_value = (*color, 1)
        shader.inputs["Roughness"].default_value = 0.18
        return m

    data = bpy.data.meshes.new("Surface")
    data.from_pydata((mesh.vertices / 1000).tolist(), [], mesh.faces.tolist())
    data.update()
    obj = bpy.data.objects.new("Subject", data)
    scene.collection.objects.link(obj)
    for poly in data.polygons:
        poly.use_smooth = True
    data.normals_split_custom_set_from_vertices(mesh.vertex_normals.tolist())
    paint = material(rig.get("paint", [0.22, 0.28, 0.34]))
    data.materials.append(paint)
    if rig.get("zebra"):
        tree = paint.node_tree
        n = tree.nodes
        geom = n.new("ShaderNodeTexCoord")
        wave = n.new("ShaderNodeTexWave")
        wave.bands_direction = "Z"
        wave.inputs["Scale"].default_value = 5
        emit = n.new("ShaderNodeEmission")
        tree.links.new(geom.outputs["Reflection"], wave.inputs["Vector"])
        tree.links.new(wave.outputs[0], emit.inputs[0])
        tree.links.new(emit.outputs[0], n.get("Material Output").inputs[0])
    for wall in rig.get("walls", []):
        bpy.ops.mesh.primitive_cube_add(
            size=1, location=wall["center"], rotation=wall.get("rotation", [0] * 3)
        )
        o = bpy.context.object
        o.scale = wall["size"]
        o.visible_camera = False
        o.data.materials.append(material(wall.get("color", [0.7] * 3)))
    bpy.ops.object.camera_add()
    cam = bpy.context.object
    scene.camera = cam
    cam.matrix_world = (
        Matrix.Translation(Vector(np.array(c.eye) / 1000))
        @ Matrix(c.R.T @ np.diag([1, -1, -1])).to_4x4()
    )
    w, h = c.size
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.lens = cam.data.sensor_width * c.focal / w
    cam.data.shift_x = -c.crop[0] / w
    cam.data.shift_y = c.crop[1] / (w * c.aspect)
    scene.render.pixel_aspect_x = max(1, c.aspect)
    scene.render.pixel_aspect_y = max(1, 1 / c.aspect)
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    for i, loc in enumerate(cards):
        bpy.ops.object.light_add(type="AREA", location=loc)
        light = bpy.context.object
        light.data.shape = "RECTANGLE"
        light.data.size = 4
        light.data.size_y = 0.45
        light.data.energy = rig.get("watts", 600)
        light.rotation_euler = (
            (Vector(mesh.centroid / 1000) - light.location)
            .to_track_quat("-Z", "Y")
            .to_euler()
        )
        path = str(out).replace("{i}", str(i))
        scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        bpy.data.objects.remove(light, do_unlink=True)
        if any(c.radial):
            redistort(Image.open(path).convert("RGB"), c).save(path)
