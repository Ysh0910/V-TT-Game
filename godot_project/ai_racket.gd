extends AnimatableBody3D

@export var ball: RigidBody3D
@export var move_speed_x := 2.2    # Lower = easier to beat, Higher = tougher AI
@export var move_speed_y := 1.2
@export var max_table_x := 0.78      # Table half-width is 0.7625m
@export var min_height_y := 0.90
@export var max_height_y := 1.35

var base_pos := Vector3.ZERO
var base_basis := Basis.IDENTITY
var current_pos := Vector3.ZERO
var ai_side_sign := -1.0

func _ready() -> void:
	# Keeps kinematic transform updates synced for moving-body physics collisions
	sync_to_physics = true
	base_pos = position
	base_basis = transform.basis
	current_pos = base_pos
	ai_side_sign = -1.0 if position.z < 0.0 else 1.0

	# Auto-find Ball if you didn't drag it into the Inspector
	if ball == null:
		ball = get_parent().get_node_or_null("Ball") as RigidBody3D

func _physics_process(delta: float) -> void:
	if ball == null:
		return

	# Track the ball only while it travels toward the AI; otherwise recenter
	var ball_coming_to_ai := (ball.linear_velocity.z * ai_side_sign) > 0.0
	var target_x := base_pos.x
	var target_y := base_pos.y

	if ball_coming_to_ai:
		target_x = clampf(ball.position.x, -max_table_x, max_table_x)
		target_y = clampf(ball.position.y, min_height_y, max_height_y)

	current_pos.x = move_toward(current_pos.x, target_x, move_speed_x * delta)
	current_pos.y = move_toward(current_pos.y, target_y, move_speed_y * delta)
	current_pos.z = base_pos.z

	# Single atomic transform update matches player_racket.gd
	transform = Transform3D(base_basis, current_pos)
