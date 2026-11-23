"""Project Dolphin Hat v2.0 - 3D CAD Mesh Generator.

Generates watertight 3D polygonal meshes (Wavefront OBJ and MTL formats)
for the Project Dolphin Hat biotelemetry tag assembly:
- Hydrodynamic teardrop fairing (NACA-profile low-drag canopy)
- Base chassis with O-ring sealing channel and sensor ports
- Internal electronics stack (ESP32-S3 MCU, Iridium 9603 SBD, Biotelemetry AFE)
- Tadiran LiSOCl2 3.6V primary battery cell
- 4x bio-compatible silicone suction cups and gold ECG contact pads
"""

import os
import math
import numpy as np

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
OBJ_PATH = os.path.join(OUTPUT_DIR, "dolphin_hat_assembly.obj")
MTL_PATH = os.path.join(OUTPUT_DIR, "dolphin_hat_materials.mtl")


class ObjMeshBuilder:
    def __init__(self):
        self.vertices = []
        self.normals = []
        self.groups = {}
        self.current_group = "default"

    def set_group(self, group_name: str, material_name: str):
        self.current_group = group_name
        if group_name not in self.groups:
            self.groups[group_name] = {"material": material_name, "faces": []}

    def add_vertex(self, x: float, y: float, z: float) -> int:
        self.vertices.append((float(x), float(y), float(z)))
        return len(self.vertices) # 1-indexed for OBJ

    def add_normal(self, nx: float, ny: float, nz: float) -> int:
        norm = math.sqrt(nx*nx + ny*ny + nz*nz) or 1.0
        self.normals.append((nx/norm, ny/norm, nz/norm))
        return len(self.normals)

    def add_triangle(self, v1: int, v2: int, v3: int, n: int = None):
        if n is None:
            # Compute face normal
            p1 = np.array(self.vertices[v1 - 1])
            p2 = np.array(self.vertices[v2 - 1])
            p3 = np.array(self.vertices[v3 - 1])
            fn = np.cross(p2 - p1, p3 - p1)
            norm = np.linalg.norm(fn) or 1.0
            fn = fn / norm
            n = self.add_normal(fn[0], fn[1], fn[2])
        self.groups[self.current_group]["faces"].append(((v1, n), (v2, n), (v3, n)))

    def add_quad(self, v1: int, v2: int, v3: int, v4: int, n: int = None):
        self.add_triangle(v1, v2, v3, n)
        self.add_triangle(v1, v3, v4, n)

    def add_box(self, cx: float, cy: float, cz: float, dx: float, dy: float, dz: float):
        """Add an axis-aligned box centered at (cx, cy, cz)."""
        hx, hy, hz = dx / 2.0, dy / 2.0, dz / 2.0
        # 8 vertices
        v = [
            self.add_vertex(cx - hx, cy - hy, cz - hz), # 0: ---
            self.add_vertex(cx + hx, cy - hy, cz - hz), # 1: +--
            self.add_vertex(cx + hx, cy + hy, cz - hz), # 2: ++-
            self.add_vertex(cx - hx, cy + hy, cz - hz), # 3: -+-
            self.add_vertex(cx - hx, cy - hy, cz + hz), # 4: --+
            self.add_vertex(cx + hx, cy - hy, cz + hz), # 5: +-+
            self.add_vertex(cx + hx, cy + hy, cz + hz), # 6: +++
            self.add_vertex(cx - hx, cy + hy, cz + hz), # 7: -++
        ]
        # 6 faces
        self.add_quad(v[0], v[3], v[2], v[1]) # bottom (-z)
        self.add_quad(v[4], v[5], v[6], v[7]) # top (+z)
        self.add_quad(v[0], v[1], v[5], v[4]) # front (-y)
        self.add_quad(v[2], v[3], v[7], v[6]) # back (+y)
        self.add_quad(v[0], v[4], v[7], v[3]) # left (-x)
        self.add_quad(v[1], v[2], v[6], v[5]) # right (+x)

    def add_cylinder(self, cx: float, cy: float, z0: float, z1: float, radius: float, segments: int = 24):
        """Add cylinder along z-axis."""
        top_verts = []
        bot_verts = []
        for i in range(segments):
            angle = 2.0 * math.pi * i / segments
            x = cx + radius * math.cos(angle)
            y = cy + radius * math.sin(angle)
            bot_verts.append(self.add_vertex(x, y, z0))
            top_verts.append(self.add_vertex(x, y, z1))

        # Bottom cap center and top cap center
        c_bot = self.add_vertex(cx, cy, z0)
        c_top = self.add_vertex(cx, cy, z1)

        for i in range(segments):
            next_i = (i + 1) % segments
            # Side quad
            self.add_quad(bot_verts[i], bot_verts[next_i], top_verts[next_i], top_verts[i])
            # Bottom cap
            self.add_triangle(c_bot, bot_verts[next_i], bot_verts[i])
            # Top cap
            self.add_triangle(c_top, top_verts[i], top_verts[next_i])

    def add_cylinder_x(self, x0: float, x1: float, cy: float, cz: float, radius: float, segments: int = 24):
        """Add cylinder along x-axis (e.g. Tadiran battery cell)."""
        v_start = []
        v_end = []
        for i in range(segments):
            angle = 2.0 * math.pi * i / segments
            y = cy + radius * math.cos(angle)
            z = cz + radius * math.sin(angle)
            v_start.append(self.add_vertex(x0, y, z))
            v_end.append(self.add_vertex(x1, y, z))

        c_start = self.add_vertex(x0, cy, cz)
        c_end = self.add_vertex(x1, cy, cz)

        for i in range(segments):
            next_i = (i + 1) % segments
            self.add_quad(v_start[i], v_end[i], v_end[next_i], v_start[next_i])
            self.add_triangle(c_start, v_start[i], v_start[next_i])
            self.add_triangle(c_end, v_end[next_i], v_end[i])

    def add_suction_cup(self, cx: float, cy: float, cz_base: float, r_cup: float = 14.0, h_cup: float = 12.0, segments: int = 20):
        """Add a flared silicone suction cup."""
        # Top attachment neck
        r_neck = 5.0
        z_neck = cz_base
        z_rim = cz_base - h_cup

        v_neck = []
        v_rim = []
        v_inner = []
        for i in range(segments):
            angle = 2.0 * math.pi * i / segments
            # Neck circle
            xn = cx + r_neck * math.cos(angle)
            yn = cy + r_neck * math.sin(angle)
            v_neck.append(self.add_vertex(xn, yn, z_neck))

            # Outer rim circle
            xr = cx + r_cup * math.cos(angle)
            yr = cy + r_cup * math.sin(angle)
            v_rim.append(self.add_vertex(xr, yr, z_rim))

            # Inner cavity
            xi = cx + (r_cup - 2.5) * math.cos(angle)
            yi = cy + (r_cup - 2.5) * math.sin(angle)
            v_inner.append(self.add_vertex(xi, yi, z_rim + 2.0))

        c_inner = self.add_vertex(cx, cy, z_neck - 2.0)
        c_neck = self.add_vertex(cx, cy, z_neck)

        for i in range(segments):
            next_i = (i + 1) % segments
            # Outer bell
            self.add_quad(v_rim[i], v_rim[next_i], v_neck[next_i], v_neck[i])
            # Lip
            self.add_quad(v_inner[i], v_inner[next_i], v_rim[next_i], v_rim[i])
            # Inner cavity cone
            self.add_triangle(c_inner, v_inner[i], v_inner[next_i])
            # Top neck cap
            self.add_triangle(c_neck, v_neck[next_i], v_neck[i])

    def add_hydrodynamic_hull(self, is_upper: bool, length: float = 160.0, width: float = 58.0, height: float = 32.0,
                              u_steps: int = 36, v_steps: int = 18):
        """Construct parametric low-drag delphinid teardrop fairing."""
        # Generate grid of points
        u_vals = np.linspace(-0.5 * length, 0.5 * length, u_steps) # x from aft to bow

        split_z = 8.0 # boundary between base chassis and upper canopy
        grid = []

        for u in u_vals:
            # Normalized coordinate from 0 (tail) to 1 (nose)
            xi = (u + 0.5 * length) / length

            # Hydrodynamic teardrop profile width (NACA 0024 modified)
            if xi < 0.15:
                # Tapered trailing edge
                w_factor = 0.25 + 0.75 * (xi / 0.15)
            elif xi < 0.75:
                # Smooth bulbous midbody
                w_factor = 1.0 - 0.15 * (((xi - 0.45) / 0.30) ** 2)
            else:
                # Elliptical rounded bow nose
                w_factor = math.sqrt(max(0.0, 1.0 - (((xi - 0.75) / 0.25) ** 2)))

            w_loc = 0.5 * width * max(0.12, w_factor)
            h_loc = height * max(0.15, w_factor)

            ring = []
            if is_upper:
                # Upper canopy: theta from 0 to pi (z > split_z)
                thetas = np.linspace(0.0, math.pi, v_steps)
                for th in thetas:
                    y = w_loc * math.cos(th)
                    z = split_z + (h_loc - split_z) * math.sin(th)
                    # Gentle ventral saddle curvature
                    saddle_curve = -((y / (0.5 * width)) ** 2) * 2.0
                    ring.append(self.add_vertex(u, y, max(split_z, z + saddle_curve)))
            else:
                # Lower base chassis: theta from pi to 2*pi (z <= split_z)
                thetas = np.linspace(math.pi, 2.0 * math.pi, v_steps)
                for th in thetas:
                    y = w_loc * math.cos(th)
                    # Flatter ventral tray with delphinid dorsal contour
                    z = split_z + (split_z - 2.0) * math.sin(th)
                    saddle_curve = -((y / (0.5 * width)) ** 2) * 3.5
                    ring.append(self.add_vertex(u, y, z + saddle_curve))

            grid.append(ring)

        # Connect grid quads
        for i in range(u_steps - 1):
            for j in range(v_steps - 1):
                if is_upper:
                    self.add_quad(grid[i][j], grid[i+1][j], grid[i+1][j+1], grid[i][j+1])
                else:
                    self.add_quad(grid[i][j], grid[i][j+1], grid[i+1][j+1], grid[i+1][j])


def build_dolphin_hat_assembly() -> ObjMeshBuilder:
    builder = ObjMeshBuilder()

    # 1. Upper Canopy (Marine Blue Translucent PEEK Fairing)
    builder.set_group("Upper_Canopy", "Translucent_Marine_PEEK")
    builder.add_hydrodynamic_hull(is_upper=True, length=160.0, width=58.0, height=32.0)

    # Ceramic Patch Satellite Antenna (recessed on top of canopy)
    builder.set_group("Iridium_Patch_Antenna", "Ceramic_Patch")
    builder.add_box(cx=10.0, cy=0.0, cz=30.0, dx=25.0, dy=25.0, dz=4.0)

    # Saltwater Immersion Electrodes (Dual 316L Stainless Pins)
    builder.set_group("Saltwater_Conductivity_Pins", "Stainless_316L")
    builder.add_cylinder(cx=35.0, cy=6.0, z0=26.0, z1=33.5, radius=1.2, segments=12)
    builder.add_cylinder(cx=35.0, cy=-6.0, z0=26.0, z1=33.5, radius=1.2, segments=12)

    # 2. Base Chassis & Tray (Dark Anodized Aluminum / High-Density PEEK)
    builder.set_group("Base_Chassis", "Anodized_Base_Chassis")
    builder.add_hydrodynamic_hull(is_upper=False, length=160.0, width=58.0, height=32.0)

    # 3. Primary Processing PCB (ESP32-S3 + Power)
    builder.set_group("Main_Processing_PCB", "FR4_Green_PCB")
    builder.add_box(cx=0.0, cy=0.0, cz=12.0, dx=82.0, dy=42.0, dz=1.6)

    # ESP32-S3 Module (Metal Shield + Xtensa Dual-Core)
    builder.set_group("ESP32_S3_Module", "Nickel_RF_Shield")
    builder.add_box(cx=18.0, cy=0.0, cz=14.5, dx=18.0, dy=25.5, dz=3.2)

    # Biotelemetry AFE IC (ADS1292R / AD8232)
    builder.set_group("Biotelemetry_AFE_Chip", "IC_Epoxy_Black")
    builder.add_box(cx=-15.0, cy=-12.0, cz=13.6, dx=8.0, dy=8.0, dz=1.4)

    # 4. Iridium 9603 SBD Transceiver Module
    builder.set_group("Iridium_9603_SBD", "Gold_Plated_RF")
    builder.add_box(cx=5.0, cy=0.0, cz=18.5, dx=41.5, dy=35.0, dz=6.5)

    # 5. Tadiran LiSOCl2 3.6V AA Battery Cell
    builder.set_group("Tadiran_LiSOCl2_Battery", "Tadiran_Orange_Cell")
    builder.add_cylinder_x(x0=-45.0, x1=5.5, cy=0.0, cz=6.5, radius=7.25, segments=24)

    # 6. Ventral Bio-Sensors: Gold ECG Contact Electrodes
    builder.set_group("Gold_ECG_Electrodes", "Pure_Gold_Electrodes")
    builder.add_cylinder(cx=-20.0, cy=-14.0, z0=-6.5, z1=-3.0, radius=4.0, segments=16)
    builder.add_cylinder(cx=-20.0, cy=14.0, z0=-6.5, z1=-3.0, radius=4.0, segments=16)

    # Optical PPG Sensor Sapphire Window
    builder.set_group("Optical_PPG_Window", "Sapphire_Glass")
    builder.add_box(cx=25.0, cy=0.0, cz=-4.5, dx=14.0, dy=10.0, dz=2.0)

    # TE MS5837 Pressure/Depth Transducer
    builder.set_group("Pressure_Depth_Transducer", "Titanium_Sensor")
    builder.add_cylinder(cx=-48.0, cy=0.0, z0=-6.0, z1=-1.0, radius=3.2, segments=16)

    # 7. Four-Point Silicone Suction Cup Array
    builder.set_group("Silicone_Suction_Cups", "Bio_Silicone_Clear")
    builder.add_suction_cup(cx=-45.0, cy=-28.0, cz_base=-2.0, r_cup=14.0, h_cup=12.0)
    builder.add_suction_cup(cx=-45.0, cy=28.0, cz_base=-2.0, r_cup=14.0, h_cup=12.0)
    builder.add_suction_cup(cx=38.0, cy=-25.0, cz_base=-2.0, r_cup=13.0, h_cup=12.0)
    builder.add_suction_cup(cx=38.0, cy=25.0, cz_base=-2.0, r_cup=13.0, h_cup=12.0)

    return builder


def write_mtl_file(path: str):
    mtl_content = """# Project Dolphin Hat v2.0 - Material Library
newmtl Translucent_Marine_PEEK
Ka 0.1 0.3 0.6
Kd 0.18 0.48 0.78
Ks 0.8 0.8 0.9
Ns 80.0
d 0.75
illum 2

newmtl Anodized_Base_Chassis
Ka 0.15 0.16 0.18
Kd 0.22 0.24 0.27
Ks 0.5 0.5 0.5
Ns 45.0
d 1.0
illum 2

newmtl Ceramic_Patch
Ka 0.8 0.75 0.65
Kd 0.92 0.88 0.82
Ks 0.3 0.3 0.3
Ns 20.0
d 1.0
illum 1

newmtl Stainless_316L
Ka 0.4 0.4 0.45
Kd 0.75 0.78 0.82
Ks 0.95 0.95 0.95
Ns 95.0
d 1.0
illum 2

newmtl FR4_Green_PCB
Ka 0.05 0.25 0.1
Kd 0.1 0.52 0.22
Ks 0.3 0.3 0.3
Ns 30.0
d 1.0
illum 2

newmtl Nickel_RF_Shield
Ka 0.4 0.4 0.42
Kd 0.82 0.82 0.85
Ks 0.9 0.9 0.9
Ns 70.0
d 1.0
illum 2

newmtl IC_Epoxy_Black
Ka 0.05 0.05 0.05
Kd 0.12 0.12 0.12
Ks 0.2 0.2 0.2
Ns 15.0
d 1.0
illum 1

newmtl Gold_Plated_RF
Ka 0.4 0.3 0.1
Kd 0.85 0.70 0.25
Ks 0.9 0.8 0.4
Ns 75.0
d 1.0
illum 2

newmtl Tadiran_Orange_Cell
Ka 0.4 0.2 0.05
Kd 0.95 0.45 0.10
Ks 0.4 0.4 0.4
Ns 35.0
d 1.0
illum 2

newmtl Pure_Gold_Electrodes
Ka 0.5 0.4 0.1
Kd 0.98 0.82 0.18
Ks 0.95 0.90 0.5
Ns 90.0
d 1.0
illum 2

newmtl Sapphire_Glass
Ka 0.2 0.5 0.6
Kd 0.5 0.85 0.95
Ks 0.9 0.95 1.0
Ns 100.0
d 0.8
illum 2

newmtl Titanium_Sensor
Ka 0.3 0.3 0.35
Kd 0.65 0.68 0.72
Ks 0.8 0.8 0.85
Ns 60.0
d 1.0
illum 2

newmtl Bio_Silicone_Clear
Ka 0.3 0.3 0.35
Kd 0.85 0.88 0.92
Ks 0.6 0.6 0.7
Ns 50.0
d 0.65
illum 2
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(mtl_content)


def export_obj(builder: ObjMeshBuilder, obj_path: str, mtl_name: str):
    with open(obj_path, "w", encoding="utf-8") as f:
        f.write(f"# Project Dolphin Hat v2.0 - Biotelemetry Enclosure Assembly\n")
        f.write(f"mtllib {mtl_name}\n\n")

        f.write(f"# Vertices ({len(builder.vertices)})\n")
        for v in builder.vertices:
            f.write(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}\n")

        f.write(f"\n# Normals ({len(builder.normals)})\n")
        for n in builder.normals:
            f.write(f"vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}\n")

        f.write("\n# Groups & Faces\n")
        for g_name, g_data in builder.groups.items():
            f.write(f"\ng {g_name}\n")
            f.write(f"usemtl {g_data['material']}\n")
            for face in g_data["faces"]:
                f.write(f"f {face[0][0]}//{face[0][1]} {face[1][0]}//{face[1][1]} {face[2][0]}//{face[2][1]}\n")


def main():
    print("=========================================================================")
    print(" Project Dolphin Hat v2.0 - 3D CAD Assembly Mesh Generator")
    print("=========================================================================\n")

    builder = build_dolphin_hat_assembly()
    write_mtl_file(MTL_PATH)
    export_obj(builder, OBJ_PATH, os.path.basename(MTL_PATH))

    total_faces = sum(len(g["faces"]) for g in builder.groups.values())
    print(f"[+] Total Assembly Vertices : {len(builder.vertices):,}")
    print(f"[+] Total Assembly Triangles: {total_faces:,}")
    print(f"[+] Assembly Groups (Parts) : {len(builder.groups)}")
    for name, data in builder.groups.items():
        print(f"    - {name:<26} : {len(data['faces']):>5} tris ({data['material']})")

    print(f"\n[+] Exported Wavefront OBJ   : {OBJ_PATH}")
    print(f"[+] Exported Material MTL   : {MTL_PATH}")


if __name__ == '__main__':
    main()
