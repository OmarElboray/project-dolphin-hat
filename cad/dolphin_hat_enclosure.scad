// ==============================================================================
// Project Dolphin Hat v2.0 — Parametric 3D CAD Enclosure Model
// Format: OpenSCAD (Parametric Solid Modeler)
// Target: High-Pressure Marine Biotelemetry Tag for Cetacean Dorsal Placement
// ==============================================================================

$fn = 64; // High mesh resolution

// ------------------------------------------------------------------------------
// GLOBAL PARAMETRIC DIMENSIONS (Millimeters)
// ------------------------------------------------------------------------------
tag_length          = 160.0; // Hydrodynamic teardrop length
tag_width           = 58.0;  // Max beam width
tag_height          = 32.0;  // Total hydrodynamic height
wall_thickness      = 3.2;   // PEEK/Polycarbonate wall thickness (200 bar rating)
saddle_radius       = 95.0;  // Ventral delphinid dorsal contour curvature

// Internal Component Envelopes
pcb_length          = 82.0;  // Main stacked electronics PCB
pcb_width           = 42.0;
pcb_thickness       = 1.6;
standoff_height     = 4.0;
standoff_dia        = 4.5;
standoff_hole_dia   = 2.2;   // M2 threaded brass insert

battery_dia         = 14.5;  // Tadiran LiSOCl2 3.6V (AA/14500 cell)
battery_length      = 50.5;

iridium_length      = 41.5;  // Iridium 9603 SBD transceiver module
iridium_width       = 35.0;
iridium_height      = 10.5;

patch_antenna_size  = 25.0;  // Ceramic satellite patch antenna
patch_antenna_thick = 4.0;

suction_cup_dia     = 28.0;  // Silicone suction cups (4x array)
suction_cup_h       = 12.0;

// Exploded View Slider (0 = Fully Assembled, 1 = Fully Exploded)
exploded_view       = 0.0;
explode_dist        = exploded_view * 45.0;

// ------------------------------------------------------------------------------
// HYDRODYNAMIC TEARDROP FAIRING SHAPE
// ------------------------------------------------------------------------------
module teardrop_profile(l, w, h) {
    hull() {
        // Forebody sphere (ellipsoidal nose)
        translate([l * 0.18, 0, h * 0.40])
            scale([l * 0.28, w * 0.50, h * 0.55])
                sphere(r=1.0);

        // Midsection bulb
        translate([l * 0.0, 0, h * 0.45])
            scale([l * 0.35, w * 0.50, h * 0.50])
                sphere(r=1.0);

        // Tapered aft trailing edge (reduces hydrodynamic drag wake)
        translate([-l * 0.45, 0, h * 0.20])
            scale([l * 0.15, w * 0.12, h * 0.20])
                sphere(r=1.0);
    }
}

// Ventral saddle curvature subtraction (matches dolphin dorsal ridge)
module saddle_cutter() {
    translate([0, 0, -saddle_radius + 4.0])
        rotate([0, 90, 0])
            cylinder(r=saddle_radius, h=tag_length * 1.5, center=true);
}

// ------------------------------------------------------------------------------
// MODULE 1: UPPER HYDRODYNAMIC CANOPY (Cover)
// ------------------------------------------------------------------------------
module upper_canopy() {
    color([0.15, 0.45, 0.75, 0.85]) // Translucent Marine Blue PEEK
    difference() {
        // Outer fairing
        intersection() {
            teardrop_profile(tag_length, tag_width, tag_height);
            // Sliced at split plane (z > 8mm)
            translate([0, 0, tag_height * 0.65])
                cube([tag_length * 1.2, tag_width * 1.2, tag_height], center=true);
        }

        // Inner cavity hollow
        translate([0, 0, -1.0])
            teardrop_profile(tag_length - 2*wall_thickness, 
                             tag_width - 2*wall_thickness, 
                             tag_height - wall_thickness);

        // Recessed top pocket for Iridium Patch Antenna
        translate([tag_length * 0.05, 0, tag_height - patch_antenna_thick - 1.0])
            cube([patch_antenna_size + 1.0, patch_antenna_size + 1.0, patch_antenna_thick + 2.0], center=true);

        // Saltwater Conductivity Switch Port (Dual 316L pins)
        translate([tag_length * 0.25, 6.0, tag_height * 0.6])
            cylinder(d=2.0, h=15.0);
        translate([tag_length * 0.25, -6.0, tag_height * 0.6])
            cylinder(d=2.0, h=15.0);

        // Fastener perimeter countersunk holes (6x M2 stainless screws)
        for (pos = [
            [-tag_length*0.35, -tag_width*0.30], [-tag_length*0.35, tag_width*0.30],
            [ 0.0,            -tag_width*0.42], [ 0.0,            tag_width*0.42],
            [ tag_length*0.30, -tag_width*0.32], [ tag_length*0.30, tag_width*0.32]
        ]) {
            translate([pos[0], pos[1], 0])
                cylinder(d=2.4, h=tag_height * 1.2);
        }
    }
}

// ------------------------------------------------------------------------------
// MODULE 2: INTERNAL ELECTRONICS STACK & BATTERY
// ------------------------------------------------------------------------------
module internal_electronics() {
    // 1. Primary Processing PCB (ESP32-S3 + Power)
    translate([0, 0, 10.0]) {
        // Green FR4 PCB
        color([0.08, 0.45, 0.18])
            difference() {
                cube([pcb_length, pcb_width, pcb_thickness], center=true);
                // M2 corner mounting holes
                for (dx = [-pcb_length/2 + 3, pcb_length/2 - 3])
                    for (dy = [-pcb_width/2 + 3, pcb_width/2 - 3])
                        translate([dx, dy, 0])
                            cylinder(d=2.2, h=5, center=true);
            }

        // ESP32-S3 Module (Metal RF Shield)
        translate([pcb_length * 0.22, 0, pcb_thickness/2 + 1.6])
            color([0.78, 0.78, 0.82])
                cube([18.0, 25.5, 3.2], center=true);

        // ADS1292R Biotelemetry AFE IC
        translate([-pcb_length * 0.15, -pcb_width * 0.25, pcb_thickness/2 + 0.6])
            color([0.1, 0.1, 0.1])
                cube([8.0, 8.0, 1.2], center=true);

        // Flash Memory & Passive Arrays
        translate([-pcb_length * 0.15, pcb_width * 0.25, pcb_thickness/2 + 0.8])
            color([0.2, 0.2, 0.2])
                cube([12.0, 10.0, 1.5], center=true);
    }

    // 2. Iridium 9603 SBD Transceiver Daughterboard
    translate([tag_length * 0.02, 0, 17.5]) {
        color([0.72, 0.72, 0.75])
            cube([iridium_length, iridium_width, iridium_height * 0.6], center=true);
        // MMCX RF Connector
        translate([iridium_length/2 - 3, 0, 4.0])
            color([0.85, 0.65, 0.15])
                cylinder(d=3.5, h=4.0);
    }

    // 3. Ceramic Patch Satellite Antenna
    translate([tag_length * 0.05, 0, 25.0])
        color([0.90, 0.85, 0.75])
            cube([patch_antenna_size, patch_antenna_size, patch_antenna_thick], center=true);

    // 4. Tadiran LiSOCl2 3.6V AA Primary Battery
    translate([-tag_length * 0.12, 0, 5.0])
        rotate([0, 90, 0])
            color([0.90, 0.45, 0.10]) // Tadiran Orange Jacket
                cylinder(d=battery_dia, h=battery_length, center=true);
}

// ------------------------------------------------------------------------------
// MODULE 3: BASE CHASSIS & SENSOR INTERFACE (Bottom Tray)
// ------------------------------------------------------------------------------
module base_chassis() {
    color([0.20, 0.22, 0.25]) // Anodized Aluminum / Dark PEEK Base
    difference() {
        // Lower portion of teardrop
        intersection() {
            teardrop_profile(tag_length, tag_width, tag_height);
            translate([0, 0, tag_height * 0.15])
                cube([tag_length * 1.2, tag_width * 1.2, tag_height * 0.40], center=true);
        }

        // Subtracted dolphin dorsal ridge curvature
        saddle_cutter();

        // Perimeter O-Ring Sealing Groove (1.5mm width x 1.2mm depth)
        translate([0, 0, 7.8])
            difference() {
                scale([0.92, 0.90, 1.0])
                    cylinder(r=tag_width/2, h=1.4, center=true);
                scale([0.87, 0.85, 1.1])
                    cylinder(r=tag_width/2, h=1.5, center=true);
            }

        // Pressure Sensor Port (TE MS5837 Exposure)
        translate([-tag_length * 0.32, 0, -5])
            cylinder(d=6.0, h=15.0);

        // Gold ECG Contact Electrode Pockets (Differential Pair)
        translate([-tag_length * 0.10, -tag_width * 0.25, -5])
            cylinder(d=8.0, h=15.0);
        translate([-tag_length * 0.10,  tag_width * 0.25, -5])
            cylinder(d=8.0, h=15.0);

        // PPG Optical Window Pocket (Green + IR LEDs & Photodiode)
        translate([tag_length * 0.15, 0, -5])
            cube([14.0, 10.0, 15.0], center=true);
    }

    // Internal PCB Standoff Bosses (4x M2)
    for (dx = [-pcb_length/2 + 3, pcb_length/2 - 3]) {
        for (dy = [-pcb_width/2 + 3, pcb_width/2 - 3]) {
            translate([dx, dy, 4.0])
                difference() {
                    cylinder(d=standoff_dia, h=standoff_height);
                    cylinder(d=standoff_hole_dia, h=standoff_height + 1);
                }
        }
    }
}

// ------------------------------------------------------------------------------
// MODULE 4: SUCTION CUP ATTACHMENT FLANGES & BIO-SENSORS
// ------------------------------------------------------------------------------
module suction_cup_mounts() {
    // 4-point bio-compatible medical silicone suction cup array
    positions = [
        [-tag_length * 0.30, -tag_width * 0.50],
        [-tag_length * 0.30,  tag_width * 0.50],
        [ tag_length * 0.25, -tag_width * 0.45],
        [ tag_length * 0.25,  tag_width * 0.45]
    ];

    color([0.85, 0.85, 0.90, 0.70]) // Clear medical silicone
    for (p = positions) {
        translate([p[0], p[1], -suction_cup_h + 2.0]) {
            // Flexible flared cup bell
            cylinder(d1=suction_cup_dia, d2=10.0, h=suction_cup_h);
            // Internal vacuum cavity
            translate([0, 0, -0.5])
                cylinder(d1=suction_cup_dia - 3.0, d2=7.0, h=suction_cup_h - 2.0);
        }
    }

    // Gold ECG Contact Electrodes (Ventral side)
    color([0.95, 0.80, 0.20]) {
        translate([-tag_length * 0.10, -tag_width * 0.25, -1.0])
            cylinder(d=7.5, h=2.0);
        translate([-tag_length * 0.10,  tag_width * 0.25, -1.0])
            cylinder(d=7.5, h=2.0);
    }

    // Sapphire Optical PPG Window
    color([0.6, 0.9, 0.9, 0.8])
        translate([tag_length * 0.15, 0, -1.0])
            cube([13.0, 9.0, 2.0], center=true);
}

// ------------------------------------------------------------------------------
// TOP-LEVEL ASSEMBLY WITH EXPLODED VIEW CONTROL
// ------------------------------------------------------------------------------
module dolphin_hat_assembly() {
    // Upper canopy lifts upward
    translate([0, 0, explode_dist * 1.8])
        upper_canopy();

    // Electronics & RF stack lifts to intermediate height
    translate([0, 0, explode_dist * 0.9])
        internal_electronics();

    // Base chassis remains stationary
    base_chassis();

    // Suction cups & ventral sensors drop downward
    translate([0, 0, -explode_dist * 0.8])
        suction_cup_mounts();
}

// Render complete assembly
dolphin_hat_assembly();
