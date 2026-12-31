extends RigidBody3D

# Step 1: Serve settings (Inspector values will override these defaults)
@export var serve_pos := Vector3(0.0, 1.15, -1.1)
@export var serve_velocity := Vector3(0.0, 1.8, 2.6)

# Step 2: Racket hit settings
@export var hit_dir_z := -1.0         # -1.0 sends ball to opponent (-Z); flip to 1.0 if needed
@export var base_hit_speed := 4.2     # Minimum forward shot speed (m/s)
@export var min_hit_speed := 3.6
@export var max_hit_speed := 7.5
@export var base_hit_vy := 1.8        # Upward lift at base_hit_speed to clear the net
@export var swing_vel_bonus := 0.55   # Extra speed from physical racket movement (racket_velocity.z)
@export var phone_swing_bonus := 1.3  # Extra speed from CV swing spike (latest_swing)
@export var side_aim_scale := 0.55    # Sideways steering from racket horizontal sweep
@export var max_side_speed := 2.2
@export var topspin_gravity := 3.2    # Downward Magnus pull on heavy topspin shots

# Step 3: AI return settings
@export var ai_hit_speed := 4.2
@export var ai_hit_vy := 1.8
@export var ai_aim_range_x := 0.50     # Keeps returns well inside table edges
@export var ai_est_flight_time := 0.48 # Approx. time (s) to bounce on your side

# Leave empty to use the built-in generated ping-pong "tok", or drop in a .wav/.mp3
@export var hit_sound: AudioStream

var sfx_player: AudioStreamPlayer
var bounce_sound_cooldown := 0.0
var needs_reset := false
var reset_timer := 0.0
var hit_cooldown := 0.0
var ball_topspin := 0.0

func _ready() -> void:
	contact_monitor = true
	max_contacts_reported = 4
	continuous_cd = true
	queue_serve()

	sfx_player = AudioStreamPlayer.new()
	sfx_player.stream = hit_sound if hit_sound != null else _make_ping_pong_tok()
	sfx_player.max_polyphony = 4
	add_child(sfx_player)

func _input(event: InputEvent) -> void:
	if event.is_action_pressed("ui_accept"):
		queue_serve()

func _physics_process(delta: float) -> void:
	if hit_cooldown > 0.0:
		hit_cooldown = maxf(hit_cooldown - delta, 0.0)
	if bounce_sound_cooldown > 0.0:
		bounce_sound_cooldown = maxf(bounce_sound_cooldown - delta, 0.0)

	if position.y < 0.0 or absf(position.z) > 3.5 or absf(position.x) > 2.5:
		reset_timer += delta
		if reset_timer >= 0.8:
			queue_serve()
	else:
		reset_timer = 0.0

func queue_serve() -> void:
	needs_reset = true
	reset_timer = 0.0
	hit_cooldown = 0.0
	ball_topspin = 0.0
	sleeping = false

func _integrate_forces(state: PhysicsDirectBodyState3D) -> void:
	if needs_reset:
		state.transform.origin = serve_pos
		state.linear_velocity = serve_velocity
		state.angular_velocity = Vector3.ZERO
		ball_topspin = 0.0
		needs_reset = false
		return

	# Magnus downward curve for topspin loops
	if ball_topspin > 0.05:
		state.linear_velocity.y -= ball_topspin * topspin_gravity * state.step

	var can_hit_racket := hit_cooldown <= 0.0
	for i in range(state.get_contact_count()):
		var collider := state.get_contact_collider_object(i)
		if can_hit_racket and collider is Node and collider.name == "PlayerRacket":
			_apply_racket_hit(state, collider)
			break
		elif can_hit_racket and collider is Node and collider.name == "AIRacket":
			_apply_ai_hit(state)
			break
		elif bounce_sound_cooldown <= 0.0 and collider is Node and collider.name != "PlayerRacket" and collider.name != "AIRacket":
			if state.get_contact_local_normal(i).y > 0.5 and absf(state.linear_velocity.y) > 0.5:
				bounce_sound_cooldown = 0.14
				ball_topspin *= 0.45
				call_deferred("_play_tok", 1.35, -6.0)

func _apply_racket_hit(state: PhysicsDirectBodyState3D, racket: Node) -> void:
	var r_vel := Vector3.ZERO
	var v = racket.get("racket_velocity")
	if v is Vector3:
		r_vel = v

	var swing_power := 0.0
	var s = racket.get("latest_swing")
	if s is float or s is int:
		swing_power = float(s)

	var forward_swing := maxf(r_vel.z * hit_dir_z, 0.0)
	var forward_speed := clampf(
		base_hit_speed + forward_swing * swing_vel_bonus + swing_power * phone_swing_bonus,
		min_hit_speed,
		max_hit_speed
	)

	# Upward hand brush while swinging forward generates topspin dip
	var upward_brush := maxf(r_vel.y, 0.0)
	ball_topspin = clampf(upward_brush * 0.65, 0.0, 1.5)

	var speed_lift_offset := (forward_speed - base_hit_speed) * 0.18
	var height_bonus := clampf((1.05 - state.transform.origin.y) * 1.2, -0.3, 0.5)
	var vy := clampf(base_hit_vy - speed_lift_offset + height_bonus + ball_topspin * 0.25, 1.1, 2.6)

	var vx := clampf(r_vel.x * side_aim_scale, -max_side_speed, max_side_speed)
	var hit_vel := Vector3(vx, vy, forward_speed * hit_dir_z)

	state.linear_velocity = hit_vel
	state.angular_velocity = Vector3.ZERO
	hit_cooldown = 0.18
	var pitch := clampf(0.95 + (forward_speed - base_hit_speed) * 0.05, 0.9, 1.15)
	call_deferred("_play_tok", pitch, 0.0)
	print("HIT! vel=%s | swing=%.2f | topspin=%.2f" % [str(hit_vel), swing_power, ball_topspin])

func _apply_ai_hit(state: PhysicsDirectBodyState3D) -> void:
	var ai_dir_z := -hit_dir_z
	ball_topspin = 0.0

	var target_x := randf_range(-ai_aim_range_x, ai_aim_range_x)
	var vx := clampf((target_x - state.transform.origin.x) / maxf(ai_est_flight_time, 0.2), -1.8, 1.8)

	var height_bonus := clampf((1.05 - state.transform.origin.y) * 1.2, -0.3, 0.5)
	var vy := clampf(ai_hit_vy + height_bonus, 1.2, 2.3)

	var hit_vel := Vector3(vx, vy, ai_hit_speed * ai_dir_z)
	state.linear_velocity = hit_vel
	state.angular_velocity = Vector3.ZERO
	hit_cooldown = 0.18
	call_deferred("_play_tok", 0.92, -1.5)
	print("AI HIT! vel=%s" % str(hit_vel))

func _play_tok(pitch: float, volume_db: float) -> void:
	if sfx_player == null:
		return
	sfx_player.pitch_scale = pitch
	sfx_player.volume_db = volume_db
	sfx_player.play()

func _make_ping_pong_tok() -> AudioStreamWAV:
	var mix_rate := 44100
	var duration := 0.06
	var sample_count := int(mix_rate * duration)
	var bytes := PackedByteArray()
	bytes.resize(sample_count * 2)

	var phase := 0.0
	for i in range(sample_count):
		var t := float(i) / float(mix_rate)
		var freq := lerpf(620.0, 340.0, clampf(t / 0.025, 0.0, 1.0))
		phase += TAU * freq / float(mix_rate)

		var body := sin(phase) * exp(-t * 85.0) * 0.65
		var ping := sin(TAU * 1750.0 * t) * exp(-t * 150.0) * 0.30
		var click := randf_range(-1.0, 1.0) * exp(-t * 950.0) * 0.35

		var sample := clampf((body + ping + click) * 0.85, -1.0, 1.0)
		var pcm := clampi(int(round(sample * 32767.0)), -32768, 32767)
		bytes.encode_s16(i * 2, pcm)

	var wav := AudioStreamWAV.new()
	wav.format = AudioStreamWAV.FORMAT_16_BITS
	wav.mix_rate = mix_rate
	wav.stereo = false
	wav.data = bytes
	return wav
