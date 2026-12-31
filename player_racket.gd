extends AnimatableBody3D

var tcp_server := TCPServer.new()
var ws_peer := WebSocketPeer.new()
var cv_connected := false

var base_pos := Vector3.ZERO
var base_quat := Quaternion.IDENTITY
var base_scale := Vector3.ONE
var current_pos := Vector3.ZERO
var current_quat := Quaternion.IDENTITY

# Tracked targets from Python MediaPipe tracker
var target_pos_offset := Vector3.ZERO
var target_forehand := 0.5
var latest_swing := 0.0
var latest_vy := 0.0

# Real velocity tracking for ball.gd
var racket_velocity := Vector3.ZERO
var _prev_pos := Vector3.ZERO

# Table & reach dimensions (matches 1.525m x 2.74m table)
var max_table_x := 0.76
var max_height_y := 0.45
var min_height_y := -0.15
var max_forward_z := 0.55
var max_back_z := 0.25

var smooth_speed := 24.0
var rot_smooth_speed := 24.0

# Forehand / Backhand stance angles in degrees (pitch X, yaw Y, roll Z)
var forehand_deg := Vector3(-12.0,  20.0,  45.0)
var backhand_deg := Vector3(-12.0, -20.0, -45.0)
var q_forehand := Quaternion.IDENTITY
var q_backhand := Quaternion.IDENTITY

func _ready() -> void:
	sync_to_physics = true
	base_pos = position
	base_quat = quaternion
	base_scale = scale
	current_pos = base_pos
	current_quat = base_quat
	_prev_pos = global_position

	q_forehand = Quaternion.from_euler(Vector3(
		deg_to_rad(forehand_deg.x), deg_to_rad(forehand_deg.y), deg_to_rad(forehand_deg.z)
	))
	q_backhand = Quaternion.from_euler(Vector3(
		deg_to_rad(backhand_deg.x), deg_to_rad(backhand_deg.y), deg_to_rad(backhand_deg.z)
	))

	var err := tcp_server.listen(8765, "0.0.0.0")
	if err == OK:
		print("CV WebSocket server listening on port 8765")
	else:
		print("Failed to start server: ", err)

func _process(_delta: float) -> void:
	if tcp_server.is_connection_available():
		if cv_connected and ws_peer.get_ready_state() == WebSocketPeer.STATE_OPEN:
			ws_peer.close()
		var conn := tcp_server.take_connection()
		ws_peer = WebSocketPeer.new()
		ws_peer.accept_stream(conn)
		cv_connected = true
		print("Python CV tracker connected!")

	if not cv_connected:
		return

	ws_peer.poll()
	var state := ws_peer.get_ready_state()
	if state == WebSocketPeer.STATE_OPEN:
		while ws_peer.get_available_packet_count() > 0:
			var msg := ws_peer.get_packet().get_string_from_utf8()
			var data = JSON.parse_string(msg)
			if typeof(data) != TYPE_DICTIONARY:
				continue

			var x := clampf(float(data.get("x", 0.0)), -1.0, 1.0) * max_table_x
			var y_norm := clampf(float(data.get("y", 0.0)), -1.0, 1.0)
			var y := clampf(y_norm * max_height_y, min_height_y, max_height_y)

			var z_norm := clampf(float(data.get("z", 0.0)), -1.0, 1.0)
			var z := z_norm * max_forward_z if z_norm < 0.0 else z_norm * max_back_z

			target_pos_offset = Vector3(x, y, z)
			target_forehand = clampf(float(data.get("forehand", 0.5)), 0.0, 1.0)
			latest_swing = maxf(latest_swing, float(data.get("swing", 0.0)))
			latest_vy = float(data.get("vy", 0.0))

	elif state == WebSocketPeer.STATE_CLOSED:
		cv_connected = false
		print("Python CV tracker disconnected")

func _physics_process(delta: float) -> void:
	latest_swing = move_toward(latest_swing, 0.0, 4.0 * delta)

	var desired_pos := base_pos + target_pos_offset
	var stance_quat := q_backhand.slerp(q_forehand, target_forehand)
	var desired_quat := (stance_quat * base_quat).normalized()

	if current_quat.dot(desired_quat) < 0.0:
		desired_quat = -desired_quat

	var t_pos := 1.0 - exp(-smooth_speed * delta)
	var t_rot := 1.0 - exp(-rot_smooth_speed * delta)
	current_pos = current_pos.lerp(desired_pos, t_pos)
	current_quat = current_quat.slerp(desired_quat, t_rot)

	transform = Transform3D(Basis(current_quat).scaled_local(base_scale), current_pos)

	if delta > 0.0:
		racket_velocity = (global_position - _prev_pos) / delta
	_prev_pos = global_position
