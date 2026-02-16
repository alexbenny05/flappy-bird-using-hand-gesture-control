import cv2
import mediapipe as mp
import numpy as np
import random
import pygame
import time
from mediapipe.tasks.python import vision
from mediapipe.tasks.python import BaseOptions

# -----------------------------
# INIT SOUND SYSTEM
# -----------------------------
pygame.mixer.init()

jump_sound = pygame.mixer.Sound("jump.wav")
hit_sound = pygame.mixer.Sound("hit.wav")
point_sound = pygame.mixer.Sound("point.wav")

# -----------------------------
# Load MediaPipe Hand Model
# -----------------------------
model_path = "hand_landmarker.task"

options = vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1
)

detector = vision.HandLandmarker.create_from_options(options)

# -----------------------------
# Game Settings
# -----------------------------
WIDTH, HEIGHT = 900, 600

bird_x = 160
bird_y = HEIGHT // 2
bird_radius = 22

gravity = 0.55
velocity = 0
jump_strength = -10.5

pipe_width = 90
pipe_gap = 190
base_pipe_speed = 4

pipes = []
score = 0
game_over = False

# Jump cooldown
last_jump_time = 0
jump_cooldown = 0.25  # seconds

# Create pipe
def create_pipe():
    top_height = random.randint(80, HEIGHT - pipe_gap - 120)
    return {"x": WIDTH, "top": top_height, "passed": False}

pipes.append(create_pipe())

# -----------------------------
# Finger Detection
# -----------------------------
tip_ids = [4, 8, 12, 16, 20]

def count_fingers(hand_landmarks, w, h):
    lm = []
    for point in hand_landmarks:
        lm.append((int(point.x * w), int(point.y * h)))

    fingers = []

    # Thumb (x comparison)
    if lm[tip_ids[0]][0] > lm[tip_ids[0] - 1][0]:
        fingers.append(1)
    else:
        fingers.append(0)

    # Other fingers (y comparison)
    for i in range(1, 5):
        if lm[tip_ids[i]][1] < lm[tip_ids[i] - 2][1]:
            fingers.append(1)
        else:
            fingers.append(0)

    return sum(fingers)

# -----------------------------
# Drawing Functions
# -----------------------------
def draw_background(img):
    # Sky gradient effect
    for y in range(HEIGHT):
        color = (255 - y // 4, 200 - y // 6, 120 + y // 8)
        cv2.line(img, (0, y), (WIDTH, y), color, 1)

def draw_ground(img):
    ground_y = HEIGHT - 70
    cv2.rectangle(img, (0, ground_y), (WIDTH, HEIGHT), (50, 180, 70), -1)
    cv2.rectangle(img, (0, ground_y), (WIDTH, ground_y + 8), (30, 130, 40), -1)

def draw_bird(img, x, y, radius, velocity):
    # Body
    cv2.circle(img, (x, int(y)), radius, (0, 255, 255), -1)

    # Eye
    cv2.circle(img, (x + 8, int(y) - 6), 6, (255, 255, 255), -1)
    cv2.circle(img, (x + 10, int(y) - 6), 3, (0, 0, 0), -1)

    # Beak
    cv2.ellipse(img, (x + 22, int(y)), (14, 8), 0, 0, 360, (0, 140, 255), -1)

    # Wing (moves based on velocity)
    wing_offset = int(np.clip(-velocity * 2, -12, 12))
    cv2.ellipse(img, (x - 8, int(y) + wing_offset), (16, 10),
                20, 0, 360, (0, 220, 255), -1)

def draw_pipe(img, pipe):
    px = pipe["x"]
    top_h = pipe["top"]
    bottom_y = top_h + pipe_gap

    # Pipe body
    cv2.rectangle(img, (px, 0), (px + pipe_width, top_h), (0, 180, 0), -1)
    cv2.rectangle(img, (px, bottom_y), (px + pipe_width, HEIGHT - 70), (0, 180, 0), -1)

    # Pipe edge shading
    cv2.rectangle(img, (px, 0), (px + 10, top_h), (0, 255, 0), -1)
    cv2.rectangle(img, (px, bottom_y), (px + 10, HEIGHT - 70), (0, 255, 0), -1)

    # Pipe caps
    cv2.rectangle(img, (px - 5, top_h - 20), (px + pipe_width + 5, top_h), (0, 200, 0), -1)
    cv2.rectangle(img, (px - 5, bottom_y), (px + pipe_width + 5, bottom_y + 20), (0, 200, 0), -1)

# -----------------------------
# Camera Setup
# -----------------------------
cap = cv2.VideoCapture(0)
timestamp = 0

print("🐦 Flappy Bird Pro Started!")
print("✋ Show 4 or 5 fingers to JUMP")
print("Press Q to quit | Press R to restart")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    frame = cv2.resize(frame, (WIDTH, HEIGHT))

    # Create game canvas
    game_frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)

    # Background + ground
    draw_background(game_frame)
    draw_ground(game_frame)

    # Hand detection
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    timestamp += 33
    result = detector.detect_for_video(mp_image, timestamp)

    jump = False
    fingers_detected = 0

    if result.hand_landmarks:
        hand_landmarks = result.hand_landmarks[0]
        fingers_detected = count_fingers(hand_landmarks, WIDTH, HEIGHT)

        # Open palm triggers jump
        if fingers_detected >= 4:
            jump = True

    # Dynamic pipe speed increases with score
    pipe_speed = base_pipe_speed + (score // 5)

    # Game logic
    if not game_over:
        current_time = time.time()

        if jump and (current_time - last_jump_time > jump_cooldown):
            velocity = jump_strength
            jump_sound.play()
            last_jump_time = current_time

        velocity += gravity
        bird_y += velocity

        # Ground collision
        if bird_y + bird_radius > HEIGHT - 70:
            bird_y = HEIGHT - 70 - bird_radius
            game_over = True
            hit_sound.play()

        if bird_y < 0:
            bird_y = 0
            velocity = 0

        # Move pipes
        for pipe in pipes:
            pipe["x"] -= pipe_speed

        # Add new pipes
        if pipes[-1]["x"] < WIDTH - 320:
            pipes.append(create_pipe())

        # Score system
        for pipe in pipes:
            if pipe["x"] + pipe_width < bird_x and not pipe["passed"]:
                pipe["passed"] = True
                score += 1
                point_sound.play()

        # Remove old pipes
        if pipes[0]["x"] < -pipe_width - 50:
            pipes.pop(0)

        # Collision detection
        for pipe in pipes:
            px = pipe["x"]
            top_h = pipe["top"]
            bottom_y = top_h + pipe_gap

            if bird_x + bird_radius > px and bird_x - bird_radius < px + pipe_width:
                if bird_y - bird_radius < top_h or bird_y + bird_radius > bottom_y:
                    game_over = True
                    hit_sound.play()

    # Draw pipes
    for pipe in pipes:
        draw_pipe(game_frame, pipe)

    # Draw bird
    draw_bird(game_frame, bird_x, bird_y, bird_radius, velocity)

    # UI text
    cv2.putText(game_frame, f"Score: {score}", (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 4)

    cv2.putText(game_frame, f"Speed: {pipe_speed}", (20, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (220, 255, 255), 2)

    cv2.putText(game_frame, f"Fingers: {fingers_detected}", (20, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (220, 255, 255), 2)

    if game_over:
        cv2.putText(game_frame, "GAME OVER!", (WIDTH // 2 - 200, HEIGHT // 2 - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.3, (0, 0, 255), 6)

        cv2.putText(game_frame, "Press R to Restart", (WIDTH // 2 - 240, HEIGHT // 2 + 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 4)

    # Show window
    cv2.imshow("Flappy Bird Pro - Hand Control", game_frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    if key == ord("r"):
        bird_y = HEIGHT // 2
        velocity = 0
        pipes = [create_pipe()]
        score = 0
        game_over = False
        last_jump_time = 0

cap.release()
cv2.destroyAllWindows()
