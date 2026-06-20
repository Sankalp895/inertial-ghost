extends Node3D

# ─── tunables ────────────────────────────────────────────────────────────────
const DATA_PATH        := "res://scenario.json"
const PLAYBACK_SPEEDS  := [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
const DEFAULT_SPEED    := 2        # index into PLAYBACK_SPEEDS (1.0×)
const FRAME_RATE       := 30.0     # simulation frames per second at 1×
const TRAIL_FADE_FRAMES:= 150      # how many past frames each trail shows
const ROTOR_SPIN_SPEED := 20.0     # rad/s
const CAM_LERP         := 5.0      # follow-cam smoothness
const MIN_BUILDING_H   := 22       # buildings taller than drone cruise (25m)
const MAX_BUILDING_H   := 42       # skyscrapers — drone flies in the canyon

# ─── colors ──────────────────────────────────────────────────────────────────
const COL_GPS_TRAIL    := Color(0.25, 0.65, 1.0,  1.0)
const COL_GHOST_TRAIL  := Color(0.1,  1.0,  0.75, 1.0)
const COL_IMU_TRAIL    := Color(1.0,  0.5,  0.05, 1.0)
const COL_GROUND       := Color(0.03, 0.07, 0.03, 1.0)
const COL_GRID         := Color(0.0,  0.35, 0.15, 0.6)
const COL_BUILD_BASE   := Color(0.06, 0.14, 0.26, 1.0)
const COL_BUILD_GLOW   := Color(0.0,  0.45, 0.9,  1.0)
const COL_BUILD_ROOF   := Color(0.0,  1.0,  0.6,  1.0)
const COL_TARGET       := Color(1.0,  0.9,  0.0,  1.0)
const COL_TOWER        := Color(1.0,  0.85, 0.0,  1.0)
const COL_DRONE        := Color(0.6,  1.0,  0.3,  1.0)
const COL_DRONE_GLOW   := Color(0.4,  1.0,  0.1,  1.0)
const COL_GPS_LOSS_MRK := Color(1.0,  0.15, 0.15, 1.0)

# ─── state ───────────────────────────────────────────────────────────────────
var data          : Dictionary = {}
var total_frames  : int  = 0
var gps_loss_frame: int  = 0
var current_frame : int  = 0
var playing       : bool = true
var speed_idx     : int  = DEFAULT_SPEED
var follow_mode   : bool = true
var t_frac        : float = 0.0
var cam_pos       : Vector3 = Vector3(50, 60, 100)  # decoupled camera position
var minimap_cam   : Camera3D                         # overhead orthographic camera

# scene nodes (created in _ready)
var drone_node    : Node3D
var rotor_nodes   : Array[Node3D] = []
var cam           : Camera3D
var cam_pivot     : Node3D

# HUD labels
var lbl_frame     : Label
var lbl_mode      : Label
var lbl_gps       : Label
var lbl_ekf       : Label
var lbl_feat      : Label
var lbl_drift     : Label
var lbl_alt       : Label
var lbl_speed     : Label

# ImmediateMesh holders
var im_gps    : MeshInstance3D
var im_ghost  : MeshInstance3D
var im_imu    : MeshInstance3D

# cached path arrays (Vector3)
var gps_path  : PackedVector3Array
var ghost_path: PackedVector3Array
var imu_path  : PackedVector3Array

# ─────────────────────────────────────────────────────────────────────────────
func _ready() -> void:
	_regenerate_scenario()
	_load_data()
	_build_scene()
	_cache_hud_refs()
	_update_frame(0, 0.0)

func _regenerate_scenario() -> void:
	var proj    : String = ProjectSettings.globalize_path("res://").rstrip("/\\")
	var root    : String = proj.get_base_dir()
	var script  : String = root.path_join("showcase/demo_simulator.py")
	var src_out : String = root.path_join("showcase/city_3d/data/scenario.json")
	var dst_out : String = proj.path_join("scenario.json")
	var out     : Array  = []
	var ret     : int    = OS.execute("python", [script, "--generate-only"], out, true)
	if ret != 0:
		ret = OS.execute("python3", [script, "--generate-only"], out, true)
	if ret == 0:
		var src := FileAccess.open(src_out, FileAccess.READ)
		if src != null:
			var txt := src.get_as_text()
			src.close()
			var dst := FileAccess.open(dst_out, FileAccess.WRITE)
			if dst != null:
				dst.store_string(txt)
				dst.close()

# ─── data loading ─────────────────────────────────────────────────────────────
func _load_data() -> void:
	var f := FileAccess.open(DATA_PATH, FileAccess.READ)
	if f == null:
		push_error("scenario.json not found at " + DATA_PATH)
		return
	var txt := f.get_as_text()
	f.close()
	var parsed: Variant = JSON.parse_string(txt)
	if typeof(parsed) != TYPE_DICTIONARY:
		push_error("scenario.json is not a valid JSON object")
		return
	data = parsed as Dictionary
	total_frames   = int(data.get("total_frames",   900))
	gps_loss_frame = int(data.get("gps_loss_frame", 159))

	# drone_path: array of {x, y, z}  (z = unity altitude, 70 = ground level)
	# imu_drift_path: array of {x, y} (2D only — use altitudes[] for height)
	# gps_path  = drone_path frames 0..gps_loss_frame (GPS-guided segment)
	# ghost_path = drone_path frames gps_loss_frame..end (VIO/ghost estimate)
	# imu_path  = pure IMU dead-reckoning (diverges fastest)
	var raw_drone : Array = data.get("drone_path",     [])
	var raw_imu   : Array = data.get("imu_drift_path", [])
	var altitudes : Array = data.get("altitudes",      [])

	gps_path   = PackedVector3Array()
	ghost_path = PackedVector3Array()
	imu_path   = PackedVector3Array()

	for i in raw_drone.size():
		var pt  : Dictionary = raw_drone[i]
		var v   := _to3d(float(pt.get("x", 0)), float(pt.get("y", 0)), float(pt.get("z", 95.0)))
		gps_path.append(v)
		ghost_path.append(v)   # same array; trails split at gps_loss_frame

	for i in raw_imu.size():
		var pt  : Dictionary = raw_imu[i]
		var alt := float(altitudes[i]) if i < altitudes.size() else 95.0
		imu_path.append(_to3d(float(pt.get("x", 0)), float(pt.get("y", 0)), alt))

	# smooth discrete A* grid steps into continuous curves
	gps_path   = _smooth_path(gps_path,   5)
	ghost_path = _smooth_path(ghost_path, 5)
	imu_path   = _smooth_path(imu_path,   3)

func _smooth_path(path: PackedVector3Array, passes: int) -> PackedVector3Array:
	var out := PackedVector3Array(path)
	for _p in passes:
		var tmp := PackedVector3Array(out)
		for i in range(1, out.size() - 1):
			tmp[i] = (out[i - 1] + out[i] * 2.0 + out[i + 1]) * 0.25
		out = tmp
	return out

# Convert Python coords → Godot world space
# Python: x ∈ [0,100], y ∈ [0,100], unity_z ∈ [70,120]  (altitude 70=ground)
func _to3d(px: float, py: float, pz: float) -> Vector3:
	return Vector3(px, max(0.0, pz - 70.0), py)

# ─── scene construction ───────────────────────────────────────────────────────
var target_rings : Array[MeshInstance3D] = []

func _build_scene() -> void:
	_build_ground()
	_build_buildings()
	_build_towers()
	_build_gps_loss_marker()
	_build_target_marker()
	_build_drone()
	_build_trail_meshes()
	_build_camera()
	_build_minimap()

func _build_ground() -> void:
	# base plane
	var mesh := MeshInstance3D.new()
	var pm   := PlaneMesh.new()
	pm.size = Vector2(100, 100)
	mesh.mesh = pm
	mesh.position = Vector3(50, 0, 50)
	var mat := StandardMaterial3D.new()
	mat.albedo_color = COL_GROUND
	mat.roughness = 0.95
	mat.metallic = 0.1
	mesh.material_override = mat
	add_child(mesh)

	# grid lines every 10 units
	var grid := MeshInstance3D.new()
	grid.mesh = ImmediateMesh.new()
	var gmat := StandardMaterial3D.new()
	gmat.vertex_color_use_as_albedo = true
	gmat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	gmat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	grid.material_override = gmat
	var im := grid.mesh as ImmediateMesh
	im.surface_begin(Mesh.PRIMITIVE_LINES)
	for i in 11:
		var v : float = float(i) * 10.0
		im.surface_set_color(COL_GRID)
		im.surface_add_vertex(Vector3(v, 0.02, 0.0))
		im.surface_set_color(COL_GRID)
		im.surface_add_vertex(Vector3(v, 0.02, 100.0))
		im.surface_set_color(COL_GRID)
		im.surface_add_vertex(Vector3(0.0,  0.02, v))
		im.surface_set_color(COL_GRID)
		im.surface_add_vertex(Vector3(100.0, 0.02, v))
	im.surface_end()
	add_child(grid)

func _build_buildings() -> void:
	var buildings : Array = data.get("buildings", [])
	for b in buildings:
		var x1 := float(b.get("x1", 0)); var x2 := float(b.get("x2", 0))
		var y1 := float(b.get("y1", 0)); var y2 := float(b.get("y2", 0))
		var w  : float = absf(x2 - x1)
		var d  : float = absf(y2 - y1)
		var cx : float = (x1 + x2) * 0.5
		var cz : float = (y1 + y2) * 0.5
		var h  : int = int(float(MIN_BUILDING_H) + float(MAX_BUILDING_H - MIN_BUILDING_H) * absf(sin((x1 + y1) * 0.31)))
		var hf : float = float(h)

		# main glass body
		var mi  := MeshInstance3D.new()
		var bm  := BoxMesh.new()
		bm.size = Vector3(w, hf, d)
		mi.mesh = bm
		mi.position = Vector3(cx, hf * 0.5, cz)
		var mat := StandardMaterial3D.new()
		mat.albedo_color = COL_BUILD_BASE
		mat.metallic = 0.75
		mat.roughness = 0.15
		mat.emission_enabled = true
		mat.emission = COL_BUILD_GLOW
		mat.emission_energy_multiplier = 0.18
		mi.material_override = mat
		add_child(mi)

		# bright roof glow strip
		var roof := MeshInstance3D.new()
		var rm   := BoxMesh.new()
		rm.size  = Vector3(w, 0.3, d)
		roof.mesh = rm
		roof.position = Vector3(cx, hf + 0.15, cz)
		var rmat := StandardMaterial3D.new()
		rmat.albedo_color = COL_BUILD_ROOF
		rmat.emission_enabled = true
		rmat.emission = COL_BUILD_ROOF
		rmat.emission_energy_multiplier = 1.8
		rmat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		roof.material_override = rmat
		add_child(roof)

func _build_towers() -> void:
	var towers : Array = data.get("towers", [])
	for t in towers:
		var tx := float(t.get("x", 50)); var tz := float(t.get("y", 50))
		# pole
		var pole := MeshInstance3D.new()
		var cm   := CylinderMesh.new()
		cm.top_radius = 0.2; cm.bottom_radius = 0.4; cm.height = 20.0
		pole.mesh = cm
		pole.position = Vector3(tx, 10.0, tz)
		var pmat := StandardMaterial3D.new()
		pmat.albedo_color = Color(0.8, 0.7, 0.1)
		pmat.emission_enabled = true
		pmat.emission = COL_TOWER
		pmat.emission_energy_multiplier = 0.5
		pole.material_override = pmat
		add_child(pole)
		# beacon sphere
		var sphere := MeshInstance3D.new()
		var sm     := SphereMesh.new()
		sm.radius = 1.2; sm.height = 2.4
		sphere.mesh = sm
		sphere.position = Vector3(tx, 20.5, tz)
		var smat := StandardMaterial3D.new()
		smat.albedo_color = COL_TOWER
		smat.emission_enabled = true
		smat.emission = COL_TOWER
		smat.emission_energy_multiplier = 2.0
		sphere.material_override = smat
		add_child(sphere)

func _build_gps_loss_marker() -> void:
	if gps_loss_frame < gps_path.size():
		var pos := gps_path[gps_loss_frame]
		# vertical pole
		var mi  := MeshInstance3D.new()
		var cm  := CylinderMesh.new()
		cm.top_radius = 0.15; cm.bottom_radius = 0.15; cm.height = 60.0
		mi.mesh = cm
		mi.position = Vector3(pos.x, 30.0, pos.z)
		var mat := StandardMaterial3D.new()
		mat.albedo_color = COL_GPS_LOSS_MRK
		mat.emission_enabled = true
		mat.emission = COL_GPS_LOSS_MRK
		mat.emission_energy_multiplier = 1.5
		mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		mat.albedo_color.a = 0.5
		mi.material_override = mat
		add_child(mi)

func _build_target_marker() -> void:
	var tgt : Dictionary = data.get("target", {})
	if tgt.is_empty():
		return
	var tx : float = float(tgt.get("x", 50))
	var tz : float = float(tgt.get("y", 50))

	# vertical light beam
	var beam := MeshInstance3D.new()
	var bm   := CylinderMesh.new()
	bm.top_radius = 0.4; bm.bottom_radius = 0.4; bm.height = 80.0
	beam.mesh = bm
	beam.position = Vector3(tx, 40.0, tz)
	var bmat := StandardMaterial3D.new()
	bmat.albedo_color = Color(COL_TARGET.r, COL_TARGET.g, COL_TARGET.b, 0.35)
	bmat.emission_enabled = true
	bmat.emission = COL_TARGET
	bmat.emission_energy_multiplier = 3.0
	bmat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	bmat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	beam.material_override = bmat
	add_child(beam)

	# 3 concentric ground rings (pulsed in _process)
	for ri in 3:
		var ring := MeshInstance3D.new()
		var tm   := TorusMesh.new()
		tm.inner_radius = 3.0 + float(ri) * 3.5
		tm.outer_radius = 3.6 + float(ri) * 3.5
		ring.mesh = tm
		ring.position = Vector3(tx, 0.15, tz)
		var rmat := StandardMaterial3D.new()
		rmat.albedo_color = COL_TARGET
		rmat.emission_enabled = true
		rmat.emission = COL_TARGET
		rmat.emission_energy_multiplier = 2.0
		rmat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		ring.material_override = rmat
		add_child(ring)
		target_rings.append(ring)

	# landing pad disc
	var pad := MeshInstance3D.new()
	var pm  := CylinderMesh.new()
	pm.top_radius = 3.0; pm.bottom_radius = 3.0; pm.height = 0.08
	pad.mesh = pm
	pad.position = Vector3(tx, 0.06, tz)
	var pmat := StandardMaterial3D.new()
	pmat.albedo_color = Color(0.3, 0.25, 0.0)
	pmat.emission_enabled = true
	pmat.emission = COL_TARGET
	pmat.emission_energy_multiplier = 0.6
	pad.material_override = pmat
	add_child(pad)

	# star marker on top of beam
	var star := MeshInstance3D.new()
	var sm   := SphereMesh.new()
	sm.radius = 2.5; sm.height = 5.0
	star.mesh = sm
	star.position = Vector3(tx, 78.0, tz)
	var smat := StandardMaterial3D.new()
	smat.albedo_color = COL_TARGET
	smat.emission_enabled = true
	smat.emission = COL_TARGET
	smat.emission_energy_multiplier = 5.0
	smat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	star.material_override = smat
	add_child(star)

func _build_drone() -> void:
	drone_node = Node3D.new()
	drone_node.name = "Drone"
	add_child(drone_node)

	# central body
	var body := MeshInstance3D.new()
	var bm   := BoxMesh.new()
	bm.size  = Vector3(2.2, 0.5, 2.2)
	body.mesh = bm
	var bmat := StandardMaterial3D.new()
	bmat.albedo_color = COL_DRONE
	bmat.emission_enabled = true
	bmat.emission = COL_DRONE_GLOW
	bmat.emission_energy_multiplier = 1.4
	bmat.metallic = 0.6
	bmat.roughness = 0.3
	body.material_override = bmat
	drone_node.add_child(body)

	# X arm
	var armx := MeshInstance3D.new()
	var amx  := BoxMesh.new()
	amx.size = Vector3(3.8, 0.18, 0.28)
	armx.mesh = amx
	var armat := StandardMaterial3D.new()
	armat.albedo_color = Color(0.12, 0.12, 0.12)
	armat.metallic = 0.9
	armx.material_override = armat
	drone_node.add_child(armx)

	# Z arm
	var armz := MeshInstance3D.new()
	var amz  := BoxMesh.new()
	amz.size = Vector3(0.28, 0.18, 3.8)
	armz.mesh = amz
	armz.material_override = armat
	drone_node.add_child(armz)

	# 4 rotors at arm tips
	var rotor_offsets : Array = [Vector3(-1.9, 0.22, 0.0), Vector3(1.9, 0.22, 0.0),
								 Vector3(0.0, 0.22, -1.9), Vector3(0.0, 0.22,  1.9)]
	for off in rotor_offsets:
		var cap  := MeshInstance3D.new()
		var cpm  := CylinderMesh.new()
		cpm.top_radius = 0.25; cpm.bottom_radius = 0.25; cpm.height = 0.28
		cap.mesh = cpm
		cap.position = off
		var cmat := StandardMaterial3D.new()
		cmat.albedo_color = COL_DRONE_GLOW
		cmat.emission_enabled = true
		cmat.emission = COL_DRONE_GLOW
		cmat.emission_energy_multiplier = 2.0
		cap.material_override = cmat
		drone_node.add_child(cap)

		var disc := MeshInstance3D.new()
		var dm   := CylinderMesh.new()
		dm.top_radius = 1.0; dm.bottom_radius = 1.0; dm.height = 0.04
		disc.mesh = dm
		disc.position = off + Vector3(0, 0.2, 0)
		var dmat := StandardMaterial3D.new()
		dmat.albedo_color = Color(0.4, 0.9, 0.4, 0.5)
		dmat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		dmat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		disc.material_override = dmat
		drone_node.add_child(disc)
		rotor_nodes.append(disc)

	# minimap beacon — large bright disc visible from overhead only (layer 2)
	var beacon := MeshInstance3D.new()
	var bm2    := CylinderMesh.new()
	bm2.top_radius = 5.0; bm2.bottom_radius = 5.0; bm2.height = 0.1
	beacon.mesh = bm2
	beacon.position = Vector3(0, 1.5, 0)
	beacon.layers = 2                         # only visible to minimap camera
	var bmat2 := StandardMaterial3D.new()
	bmat2.albedo_color = Color(1.0, 1.0, 0.0, 1.0)
	bmat2.emission_enabled = true
	bmat2.emission = Color(1.0, 1.0, 0.0)
	bmat2.emission_energy_multiplier = 4.0
	bmat2.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	beacon.material_override = bmat2
	drone_node.add_child(beacon)

func _build_trail_meshes() -> void:
	im_gps   = _make_trail_node("TrailGPS")
	im_ghost = _make_trail_node("TrailGhost")
	im_imu   = _make_trail_node("TrailIMU")

func _make_trail_node(nm: String) -> MeshInstance3D:
	var mi  := MeshInstance3D.new()
	mi.name = nm
	mi.mesh = ImmediateMesh.new()
	var mat := StandardMaterial3D.new()
	mat.vertex_color_use_as_albedo = true
	mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	mat.no_depth_test = false
	mi.material_override = mat
	add_child(mi)
	return mi

func _build_camera() -> void:
	cam_pivot = Node3D.new()
	cam_pivot.name = "CamPivot"
	add_child(cam_pivot)
	cam = $Camera3D
	cam.cull_mask = cam.cull_mask & ~(1 << 1)  # hide layer-2 objects (minimap beacon)

func _build_minimap() -> void:
	# SubViewport shares the same World3D — overhead cam sees the same 3D scene
	var sub_vp := SubViewport.new()
	sub_vp.size = Vector2i(260, 260)
	sub_vp.render_target_update_mode = SubViewport.UPDATE_ALWAYS
	sub_vp.transparent_bg = false

	minimap_cam = Camera3D.new()
	minimap_cam.projection = Camera3D.PROJECTION_ORTHOGONAL
	minimap_cam.size = 115.0            # shows full 100×100 city with margin
	minimap_cam.near = 0.1
	minimap_cam.far = 300.0
	minimap_cam.position = Vector3(50, 150, 50)
	minimap_cam.rotation_degrees = Vector3(-90, 0, 0)
	minimap_cam.cull_mask = 0xFFFFFF    # sees all layers including beacon (layer 2)
	sub_vp.add_child(minimap_cam)

	# SubViewport lives inside the container — NOT added to Node3D
	var container := SubViewportContainer.new()
	container.stretch = true
	container.anchor_left   = 1.0; container.anchor_right  = 1.0
	container.anchor_top    = 1.0; container.anchor_bottom = 1.0
	container.offset_left   = -270.0; container.offset_right  = -10.0
	container.offset_top    = -270.0; container.offset_bottom = -10.0
	container.add_child(sub_vp)

	# Dark border frame behind the map
	var frame := ColorRect.new()
	frame.anchor_left   = 1.0; frame.anchor_right  = 1.0
	frame.anchor_top    = 1.0; frame.anchor_bottom = 1.0
	frame.offset_left   = -275.0; frame.offset_right  = -5.0
	frame.offset_top    = -297.0; frame.offset_bottom = -5.0
	frame.color = Color(0.0, 0.25, 0.1, 0.85)

	# "2D MAP" label
	var lbl := Label.new()
	lbl.text = "2D MAP  (top-down)"
	lbl.anchor_left   = 1.0; lbl.anchor_right  = 1.0
	lbl.anchor_top    = 1.0; lbl.anchor_bottom = 1.0
	lbl.offset_left   = -270.0; lbl.offset_right  = -10.0
	lbl.offset_top    = -292.0; lbl.offset_bottom = -272.0
	lbl.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	lbl.add_theme_color_override("font_color", Color(0.2, 1.0, 0.5))

	var hud := $HUD
	hud.add_child(frame)
	hud.add_child(lbl)
	hud.add_child(container)
	# world_3d must be set AFTER the SubViewport is in the scene tree
	sub_vp.world_3d = get_world_3d()

# ─── HUD helpers ─────────────────────────────────────────────────────────────
func _cache_hud_refs() -> void:
	var hud := $HUD
	lbl_frame = hud.get_node("TelemetryPanel/VBox/FrameLabel")
	lbl_mode  = hud.get_node("TelemetryPanel/VBox/ModeLabel")
	lbl_gps   = hud.get_node("TelemetryPanel/VBox/GPSLabel")
	lbl_ekf   = hud.get_node("TelemetryPanel/VBox/EKFLabel")
	lbl_feat  = hud.get_node("TelemetryPanel/VBox/FeatLabel")
	lbl_drift = hud.get_node("TelemetryPanel/VBox/DriftLabel")
	lbl_alt   = hud.get_node("TelemetryPanel/VBox/AltLabel")
	lbl_speed = hud.get_node("TelemetryPanel/VBox/SpeedLabel")

# ─── main loop ────────────────────────────────────────────────────────────────
func _process(delta: float) -> void:
	if playing:
		t_frac += delta * FRAME_RATE * PLAYBACK_SPEEDS[speed_idx]
		if t_frac >= float(total_frames - 1):
			t_frac = float(total_frames - 1)
			playing = false
		current_frame = int(t_frac)

	var frac : float = t_frac - float(current_frame)
	_update_frame(current_frame, frac)

func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and not event.echo:
		match event.keycode:
			KEY_SPACE:
				playing = !playing
			KEY_R:
				t_frac = 0.0; current_frame = 0; playing = true
			KEY_F:
				follow_mode = true
			KEY_O:
				follow_mode = false
			KEY_N:
				t_frac = float(mini(current_frame + 1, total_frames - 1))
				current_frame = int(t_frac)
			KEY_B:
				t_frac = float(maxi(current_frame - 1, 0))
				current_frame = int(t_frac)
			KEY_EQUAL, KEY_KP_ADD:
				speed_idx = mini(speed_idx + 1, PLAYBACK_SPEEDS.size() - 1)
			KEY_MINUS, KEY_KP_SUBTRACT:
				speed_idx = maxi(speed_idx - 1, 0)

# ─── per-frame update ─────────────────────────────────────────────────────────
func _update_frame(f: int, frac: float = 0.0) -> void:
	_update_drone_position(f, frac)
	_draw_trails(f)
	_update_camera(f)
	_update_hud(f)
	_animate_target_rings()

func _animate_target_rings() -> void:
	var t : float = Time.get_ticks_msec() * 0.001
	for i in target_rings.size():
		var pulse : float = 0.85 + 0.15 * sin(t * 2.5 + float(i) * 1.1)
		target_rings[i].scale = Vector3(pulse, 1.0, pulse)
		var mat := target_rings[i].material_override as StandardMaterial3D
		if mat:
			mat.emission_energy_multiplier = 1.5 + 1.5 * sin(t * 2.5 + float(i) * 1.1)

func _update_drone_position(f: int, frac: float) -> void:
	if gps_path.size() < 2:
		return
	var f0 := mini(f,     gps_path.size() - 1)
	var f1 := mini(f + 1, gps_path.size() - 1)
	var target := gps_path[f0].lerp(gps_path[f1], frac)
	drone_node.position = drone_node.position.lerp(target, 6.0 * get_process_delta_time())
	var spin := ROTOR_SPIN_SPEED * get_process_delta_time()
	for i in rotor_nodes.size():
		rotor_nodes[i].rotate_y((1.0 if i % 2 == 0 else -1.0) * spin)

func _draw_trails(f: int) -> void:
	# GPS trail: only the GPS-guided segment (before loss), faded window
	var gps_end   := mini(f, gps_loss_frame)
	var gps_start := maxi(0, gps_end - TRAIL_FADE_FRAMES)
	_draw_one_trail(im_gps,   gps_path,   gps_start, gps_end, COL_GPS_TRAIL)

	# Ghost trail: VIO/ghost estimate segment (after GPS loss)
	var ghost_start := maxi(gps_loss_frame, f - TRAIL_FADE_FRAMES)
	if f >= gps_loss_frame:
		_draw_one_trail(im_ghost, ghost_path, ghost_start, f, COL_GHOST_TRAIL)
	else:
		(im_ghost.mesh as ImmediateMesh).clear_surfaces()

	# IMU dead-reckoning trail — always shown from GPS-loss onward
	var imu_start := maxi(gps_loss_frame, f - TRAIL_FADE_FRAMES)
	if f >= gps_loss_frame:
		_draw_one_trail(im_imu, imu_path, imu_start, f, COL_IMU_TRAIL)
	else:
		(im_imu.mesh as ImmediateMesh).clear_surfaces()

func _draw_one_trail(mi: MeshInstance3D, path: PackedVector3Array,
					 start: int, end: int, col: Color) -> void:
	var im := mi.mesh as ImmediateMesh
	im.clear_surfaces()
	if path.size() < 2 or end < 1:
		return
	im.surface_begin(Mesh.PRIMITIVE_LINES)
	for i in range(maxi(start, 1), mini(end + 1, path.size())):
		var t    := float(i - start) / float(TRAIL_FADE_FRAMES)
		var fade := col
		fade.a   = clampf(t, 0.05, 1.0)
		im.surface_set_color(fade)
		im.surface_add_vertex(path[i - 1])
		im.surface_set_color(fade)
		im.surface_add_vertex(path[i])
	im.surface_end()

func _update_camera(f: int) -> void:
	if f >= gps_path.size():
		return
	var drone_pos := drone_node.position
	var delta     := get_process_delta_time()
	if follow_mode:
		var desired := drone_pos + Vector3(0, 30, 45)
		# cam_pos lerps independently at a slow rate — decoupled from drone jitter
		cam_pos = cam_pos.lerp(desired, 2.5 * delta)
		cam.global_position = cam_pos
		# look-at also uses cam_pos target so it doesn't snap
		var look_target := drone_pos + Vector3(0, 4, 0)
		cam.look_at(look_target, Vector3.UP)
	else:
		var angle : float = float(f) * 0.002
		var r     : float = 100.0
		cam_pos = Vector3(50.0 + r * cos(angle), 70.0, 50.0 + r * sin(angle))
		cam.global_position = cam_pos
		cam.look_at(Vector3(50, 10, 50), Vector3.UP)

func _update_hud(f: int) -> void:
	var gps_sig   : Array = data.get("gps_signal",     [])
	var ekf_conf  : Array = data.get("ekf_confidence", [])
	var feat_cnt  : Array = data.get("feature_count",  [])

	var gps_val  : float = float(gps_sig[f])  if f < gps_sig.size()  else 0.0
	var ekf_val  : float = float(ekf_conf[f]) if f < ekf_conf.size() else 0.0
	var feat_val : int   = int(feat_cnt[f])   if f < feat_cnt.size() else 0

	var alt  : float = gps_path[f].y if f < gps_path.size() else 0.0
	var drift := 0.0
	if f < gps_path.size() and f < imu_path.size():
		drift = gps_path[f].distance_to(imu_path[f])

	var spd := 0.0
	if f > 0 and f < gps_path.size():
		spd = gps_path[f].distance_to(gps_path[f-1]) * FRAME_RATE

	var mode_str := "GPS ACTIVE" if f < gps_loss_frame else "GHOST MODE (GPS DENIED)"
	var mode_col := Color(0.2, 1.0, 0.4) if f < gps_loss_frame else Color(1.0, 0.4, 0.2)

	lbl_frame.text = "Frame: %d / %d" % [f, total_frames]
	lbl_mode.text  = "Mode: " + mode_str
	lbl_mode.add_theme_color_override("font_color", mode_col)
	lbl_gps.text   = "GPS Signal:   %.2f" % gps_val
	lbl_ekf.text   = "EKF Conf:     %.2f" % ekf_val
	lbl_feat.text  = "VIO Features: %d"   % feat_val
	lbl_drift.text = "IMU Drift:    %.1f m" % drift
	lbl_alt.text   = "Altitude:     %.1f m" % alt
	lbl_speed.text = "Speed:        %.1f m/s [%.1f×]" % [spd, PLAYBACK_SPEEDS[speed_idx]]
