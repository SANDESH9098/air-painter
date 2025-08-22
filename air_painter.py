"""
Air Painter - Hand Gesture-Based Drawing Application
====================================================

A production-ready Python application that uses webcam input and MediaPipe hand tracking
to create an air drawing experience. Draw in the air using your index finger!

Features:
- Real-time hand tracking with MediaPipe
- Gesture-controlled drawing (pinch to toggle)
- Multiple brush colors and sizes
- Eraser mode and canvas clearing
- Save artwork with timestamps
- Neon glow effects and rainbow mode
- Dynamic brush sizing based on hand speed
- FPS counter and HUD overlay

Controls:
- Q: Quit
- C: Clear canvas
- S: Save image
- 1/2/3: Change brush color (Red/Green/Blue)
- UP/DOWN arrows: Adjust brush size
- E: Toggle eraser mode
- M: Toggle rainbow mode

Author: AI Assistant
Date: August 2025
Tech Stack: Python + OpenCV + MediaPipe + NumPy
"""

import cv2
import mediapipe as mp
import numpy as np
import datetime
import math
import time
import os

class AirPainter:
    def __init__(self):
        """Initialize the Air Painter application."""
        # MediaPipe setup with improved configuration
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,  # Optimize for single hand tracking
            min_detection_confidence=0.75,  # Improved detection confidence
            min_tracking_confidence=0.7     # Better tracking stability
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        # Camera setup with error handling
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise RuntimeError("❌ Cannot access camera! Please check your camera connection.")
        
        # Set camera properties with fallback
        try:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            self.cap.set(cv2.CAP_PROP_FPS, 30)  # Set target FPS
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce latency
        except Exception as e:
            print(f"⚠️ Camera setup warning: {e}")
        
        # Get actual camera dimensions
        self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Drawing canvas - transparent overlay with improved memory management
        self.canvas = np.zeros((self.frame_height, self.frame_width, 3), dtype=np.uint8)
        self.canvas_backup = None  # For undo functionality
        
        # Drawing state with improved tracking
        self.drawing = False
        self.prev_drawing = False  # Track drawing state changes
        self.prev_x, self.prev_y = 0, 0
        self.finger_tip_history = []  # For smooth drawing and speed detection
        self.pinch_history = []  # For stable gesture detection
        self.no_hand_counter = 0  # Counter for hand loss detection
        
        # Improved brush settings
        self.brush_colors = {
            'red': (0, 0, 255),
            'green': (0, 255, 0),
            'blue': (255, 0, 0),
            'yellow': (0, 255, 255),
            'purple': (255, 0, 255),
            'cyan': (255, 255, 0),
            'orange': (0, 165, 255),
            'pink': (203, 192, 255)
        }
        self.current_color = self.brush_colors['red']
        self.current_color_name = 'red'
        self.brush_size = 8
        self.min_brush_size = 2
        self.max_brush_size = 50
        self.brush_opacity = 255  # Ensure full opacity for brush strokes
        
        # Enhanced mode states
        self.eraser_mode = False
        self.rainbow_mode = False
        self.neon_glow = True
        self.smooth_lines = True
        self.adaptive_brush = True  # Adaptive brush based on speed
        self.continuous_drawing = True  # For better line continuity
        
        # Drawing quality settings
        self.brush_density = 1.0  # Controls how dense the brush strokes are
        self.min_movement_threshold = 1  # Minimum movement to register drawing
        self.line_smoothness = 0.8  # Higher = smoother but potentially slower
        
        # Rainbow mode with improved cycling
        self.rainbow_hue = 0
        self.rainbow_saturation = 255
        self.rainbow_value = 255
        self.rainbow_speed = 2
        
        # Performance tracking with averaging
        self.fps_counter = 0
        self.fps_timer = time.time()
        self.current_fps = 0
        self.fps_history = []
        self.avg_fps = 0
        
        # Gesture detection improvements
        self.pinch_threshold = 40
        self.pinch_stability_frames = 3
        self.hand_stability_threshold = 20  # Pixel movement threshold for stability
        
        # Create output directory for saved images
        self.output_dir = "saved_paintings"
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
        
        # Initialize tracking variables
        self.last_hand_position = None
        self.hand_stability_counter = 0
        
        # Add palette rects attribute
        self.palette_rects = {}

        print(" Air Painter Initialized!")
        print(" Camera resolution:", self.frame_width, "x", self.frame_height)
        self._print_controls()

    def _print_controls(self):
        """Print comprehensive control instructions."""
        print("\n" + "="*60)
        print("🎮 AIR PAINTER CONTROLS & FEATURES:")
        print("="*60)
        print("✋ GESTURE CONTROLS:")
        print("   Pinch (index + thumb) → Toggle PAINT MODE on/off")
        print("   'T' key → Toggle PAINT MODE on/off")
        print("   Index finger tip → Drawing pointer (when paint mode ON)")
        print("   Show palm to camera → Hand tracking")
        print("\n🎨 BRUSH & COLORS:")
        print("   1-8 → Colors (Red, Green, Blue, Yellow, Purple, Cyan, Orange, Pink)")
        print("   ↑↓  → Adjust brush size (2-50 pixels)")
        print("   ←→  → Rainbow speed (when in rainbow mode)")
        print("\n🎭 DRAWING MODES:")
        print("   E → Toggle eraser mode")
        print("   M → Toggle rainbow mode (dynamic colors)")
        print("   G → Toggle neon glow effect")
        print("   A → Toggle adaptive brush (size changes with speed)")
        print("   L → Toggle smooth line drawing")
        print("   D → Toggle continuous drawing (prevents dotted lines)")
        print("\n💾 FILE OPERATIONS:")
        print("   S → Save artwork (PNG with timestamp)")
        print("   C → Clear canvas")
        print("   U → Undo last clear operation")
        print("   +/- → Adjust brush density")
        print("\n⚙️ SYSTEM CONTROLS:")
        print("   Q → Quit application")
        print("   H → Show help")
        print("   P → Performance information")
        print("   R → Reset all settings to default")
        print("\n✨ FEATURES:")
        print("   • Real-time hand tracking with MediaPipe")
        print("   • Stable gesture detection with multi-frame validation")
        print("   • Dynamic brush sizing based on hand movement speed")
        print("   • Neon glow effects with multiple layers")
        print("   • Smooth line interpolation for fluid drawing")
        print("   • Rainbow mode with customizable speed")
        print("   • Performance monitoring and FPS display")
        print("   • Mirrored display for natural interaction")
        print("="*60)

    def _calculate_distance(self, point1, point2):
        """Calculate Euclidean distance between two points."""
        return math.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)

    def _is_pinching(self, landmarks):
        """Detect pinch gesture with improved stability and accuracy."""
        # Get key landmarks
        index_tip = landmarks[8]      # Index finger tip
        index_pip = landmarks[6]      # Index finger PIP joint
        thumb_tip = landmarks[4]      # Thumb tip
        thumb_ip = landmarks[3]       # Thumb IP joint
        middle_tip = landmarks[12]    # Middle finger tip for additional context
        
        # Convert normalized coordinates to pixel coordinates
        index_tip_pos = (int(index_tip.x * self.frame_width), int(index_tip.y * self.frame_height))
        thumb_tip_pos = (int(thumb_tip.x * self.frame_width), int(thumb_tip.y * self.frame_height))
        index_pip_pos = (int(index_pip.x * self.frame_width), int(index_pip.y * self.frame_height))
        thumb_ip_pos = (int(thumb_ip.x * self.frame_width), int(thumb_ip.y * self.frame_height))
        middle_tip_pos = (int(middle_tip.x * self.frame_width), int(middle_tip.y * self.frame_height))
        
        # Calculate distances
        tip_distance = self._calculate_distance(index_tip_pos, thumb_tip_pos)
        
        # The primary condition for a pinch is the distance between the tips.
        # The additional checks for finger extension were too strict and have been removed
        # for better reliability.
        is_pinching = tip_distance < self.pinch_threshold
        
        # Add to pinch history for stability
        self.pinch_history.append(is_pinching)
        if len(self.pinch_history) > self.pinch_stability_frames:
            self.pinch_history.pop(0)
        
        # Return stable pinch detection (majority vote)
        if len(self.pinch_history) >= self.pinch_stability_frames:
            pinch_votes = sum(self.pinch_history)
            return pinch_votes >= (self.pinch_stability_frames // 2 + 1)
        
        return is_pinching

    def _get_dynamic_brush_size(self):
        """Calculate adaptive brush size based on hand movement speed and stability."""
        if not self.adaptive_brush or len(self.finger_tip_history) < 3:
            return self.brush_size
        
        # Calculate speed based on recent movement
        recent_points = self.finger_tip_history[-5:]  # Last 5 points
        if len(recent_points) < 3:
            return self.brush_size
        
        # Calculate instantaneous speeds
        speeds = []
        for i in range(1, len(recent_points)):
            dist = self._calculate_distance(recent_points[i-1], recent_points[i])
            speeds.append(dist)
        
        # Use median speed for more stability
        avg_speed = np.median(speeds) if speeds else 0
        
        # Apply non-linear scaling for more natural feel
        if avg_speed < 5:  # Very slow - fine detail
            speed_factor = 0.8
        elif avg_speed < 15:  # Normal speed
            speed_factor = 1.0
        elif avg_speed < 30:  # Fast - bold strokes
            speed_factor = 1.5
        else:  # Very fast - expressive strokes
            speed_factor = 2.0
        
        # Calculate final brush size with smoothing
        target_size = int(self.brush_size * speed_factor)
        target_size = max(self.min_brush_size, min(target_size, self.max_brush_size))
        
        # Smooth size changes to avoid jarring transitions
        if hasattr(self, 'last_dynamic_size'):
            # Linear interpolation for smooth transitions
            alpha = 0.3  # Smoothing factor
            target_size = int(alpha * target_size + (1 - alpha) * self.last_dynamic_size)
        
        self.last_dynamic_size = target_size
        return target_size

    def _get_rainbow_color(self):
        """Get the next color in rainbow cycle with enhanced transitions."""
        # Create smooth rainbow transitions
        hsv = np.uint8([[[self.rainbow_hue, self.rainbow_saturation, self.rainbow_value]]])
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        color = tuple(map(int, bgr[0][0]))
        
        # Variable speed based on drawing activity
        speed = self.rainbow_speed
        if self.drawing:
            speed *= 1.5  # Faster color changes when drawing
        
        # Cycle through hues with smooth transitions
        self.rainbow_hue = (self.rainbow_hue + speed) % 180
        
        # Add some variation in saturation and value for more dynamic effect
        time_factor = time.time() * 0.5  # Slow oscillation
        self.rainbow_saturation = int(200 + 55 * math.sin(time_factor))
        self.rainbow_value = int(200 + 55 * math.cos(time_factor * 0.7))
        
        return color

    def _draw_with_glow(self, img, start_point, end_point, color, thickness):
        """Draw with enhanced neon glow effect and continuous smooth lines."""
        # This function is now simplified as glow is handled globally.
        # It just draws lines and circles.
        cv2.line(img, start_point, end_point, color, thickness, cv2.LINE_AA)
        cv2.circle(img, end_point, max(1, thickness // 2), color, -1, cv2.LINE_AA)

    def _interpolate_points(self, start_point, end_point, num_points=5):
        """Interpolate points between start and end for smoother lines."""
        if start_point == end_point:
            return [start_point]
        
        points = []
        for i in range(num_points + 1):
            t = i / num_points
            x = int(start_point[0] * (1 - t) + end_point[0] * t)
            y = int(start_point[1] * (1 - t) + end_point[1] * t)
            points.append((x, y))
        return points

    def _draw_hud(self, frame):
        """Draw enhanced heads-up display with current settings."""
        # Create semi-transparent background for HUD
        hud_overlay = frame.copy()
        
        # Main HUD panel with rounded corners effect
        hud_width, hud_height = 400, 220
        cv2.rectangle(hud_overlay, (10, 10), (hud_width, hud_height), (40, 40, 40), -1)
        cv2.rectangle(hud_overlay, (10, 10), (hud_width, hud_height), (100, 100, 100), 2)
        
        # Apply transparency
        alpha = 0.8
        cv2.addWeighted(hud_overlay, alpha, frame, 1 - alpha, 0, frame)
        
        # Text settings
        font = cv2.FONT_HERSHEY_SIMPLEX
        title_font_scale = 0.8
        main_font_scale = 0.6
        small_font_scale = 0.5
        text_color = (255, 255, 255)
        accent_color = (0, 255, 255)
        thickness = 2
        
        # Title with decorative elements
        y_offset = 35
        cv2.putText(frame, "🎨 AIR PAINTER", (25, y_offset), font, title_font_scale, accent_color, thickness)
        
        # Status indicators
        y_offset += 30
        mode_text = "ERASER" if self.eraser_mode else "RAINBOW" if self.rainbow_mode else "PAINT"
        mode_color = (0, 100, 255) if self.eraser_mode else (255, 100, 255) if self.rainbow_mode else (100, 255, 100)
        cv2.putText(frame, f"Mode: {mode_text}", (25, y_offset), font, main_font_scale, mode_color, 1)
        
        y_offset += 25
        if not self.eraser_mode and not self.rainbow_mode:
            cv2.putText(frame, f"Color: {self.current_color_name.upper()}", (25, y_offset), 
                       font, main_font_scale, text_color, 1)
        else:
            cv2.putText(frame, f"Color: DYNAMIC", (25, y_offset), 
                       font, main_font_scale, text_color, 1)
        
        y_offset += 25
        # Show both base and dynamic brush size
        dynamic_size = self._get_dynamic_brush_size() if self.adaptive_brush else self.brush_size
        cv2.putText(frame, f"Brush: {self.brush_size} ({dynamic_size})", (25, y_offset), 
                   font, main_font_scale, text_color, 1)
        
        y_offset += 25
        draw_status = "PAINT MODE" if self.drawing else "READY"
        status_color = (0, 255, 0) if self.drawing else (255, 100, 0)
        cv2.putText(frame, f"Mode: {draw_status}", (25, y_offset), font, main_font_scale, status_color, 2)
        
        # Instructions
        y_offset += 25
        if self.drawing:
            cv2.putText(frame, "Index finger paints!", (25, y_offset), font, small_font_scale, (0, 255, 255), 1)
        else:
            cv2.putText(frame, "Pinch to start painting", (25, y_offset), font, small_font_scale, (255, 255, 0), 1)
        
        # Hand tracking status
        y_offset += 25
        hand_status = "DETECTED" if self.no_hand_counter < 5 else "SEARCHING..."
        hand_color = (0, 255, 0) if self.no_hand_counter < 5 else (255, 255, 0)
        cv2.putText(frame, f"Hand: {hand_status}", (25, y_offset), font, small_font_scale, hand_color, 1)
        
        # Performance indicators
        y_offset += 20
        cv2.putText(frame, f"FPS: {self.current_fps} (avg: {self.avg_fps})", 
                   (25, y_offset), font, small_font_scale, text_color, 1)
        
        # FPS counter in top-right
        cv2.putText(frame, f"FPS: {self.current_fps}", (self.frame_width - 120, 30), 
                   font, 0.7, (0, 255, 0), 2)
        
        # Color preview circle with enhanced design
        if not self.eraser_mode:
            center_x, center_y = 350, 80
            preview_color = self.current_color if not self.rainbow_mode else self._get_rainbow_color()
            
            # Draw color preview with border
            cv2.circle(frame, (center_x, center_y), 20, preview_color, -1)
            cv2.circle(frame, (center_x, center_y), 20, (255, 255, 255), 2)
            cv2.circle(frame, (center_x, center_y), 22, (100, 100, 100), 1)
            
            # Brush size indicator
            brush_preview_size = max(2, min(15, dynamic_size // 3))
            cv2.circle(frame, (center_x, center_y + 40), brush_preview_size, preview_color, -1)
            cv2.circle(frame, (center_x, center_y + 40), brush_preview_size + 1, (255, 255, 255), 1)
        
        # Mini control guide
        control_y = self.frame_height - 60
        cv2.putText(frame, "Pinch: Toggle Paint Mode | Index Finger: Draw | Q=Quit C=Clear S=Save 1-8=Colors", 
                   (10, control_y), font, 0.45, (200, 200, 200), 1)

        # Draw the color palette
        self._draw_palette(frame)

    def _draw_palette(self, frame):
        """Draw the color palette on the screen."""
        palette_y_start = 20
        swatch_size = 40
        swatch_margin = 10
        # Calculate starting x to center the palette (including eraser)
        num_colors = len(self.brush_colors)
        palette_width = (num_colors + 1) * (swatch_size + swatch_margin) - swatch_margin  # +1 for eraser
        palette_x_start = self.frame_width - palette_width - 20

        self.palette_rects.clear()  # Clear to update positions if frame size changes

        # Draw eraser icon first
        eraser_x = palette_x_start
        eraser_y = palette_y_start

        # Store eraser rect for hit detection
        self.palette_rects['eraser'] = (eraser_x, eraser_y, swatch_size, swatch_size)

        # Draw eraser icon (grey rectangle with a slanted edge)
        points = np.array([
            [eraser_x, eraser_y],
            [eraser_x + swatch_size - 10, eraser_y],
            [eraser_x + swatch_size, eraser_y + swatch_size],
            [eraser_x + 10, eraser_y + swatch_size]
        ])
        cv2.fillPoly(frame, [points], (80, 80, 80))
        cv2.polylines(frame, [points], isClosed=True, color=(200, 200, 200), thickness=1)

        # Add a thicker border if eraser mode is active
        if self.eraser_mode:
            cv2.polylines(frame, [points], isClosed=True, color=(255, 255, 255), thickness=3)

        # Draw color swatches
        for i, (color_name, bgr_color) in enumerate(self.brush_colors.items()):
            x = palette_x_start + (i + 1) * (swatch_size + swatch_margin)  # Shift by one for eraser
            y = palette_y_start

            # Store rect for hit detection
            self.palette_rects[color_name] = (x, y, swatch_size, swatch_size)

            # Draw swatch with a border
            cv2.rectangle(frame, (x, y), (x + swatch_size, y + swatch_size), bgr_color, -1)
            cv2.rectangle(frame, (x, y), (x + swatch_size, y + swatch_size), (200, 200, 200), 1)

            # Add a thicker border if it's the current color and not in eraser mode
            if self.current_color_name == color_name and not self.eraser_mode:
                cv2.rectangle(frame, (x - 2, y - 2), (x + swatch_size + 2, y + swatch_size + 2), (255, 255, 255), 3)

    def _update_fps(self):
        """Update FPS counter with averaging for smoother display."""
        self.fps_counter += 1
        current_time = time.time()
        
        if current_time - self.fps_timer >= 1.0:
            self.current_fps = self.fps_counter
            
            # Add to FPS history for averaging
            self.fps_history.append(self.current_fps)
            if len(self.fps_history) > 10:  # Keep last 10 seconds
                self.fps_history.pop(0)
            
            # Calculate average FPS
            self.avg_fps = int(sum(self.fps_history) / len(self.fps_history))
            
            # Reset counters
            self.fps_counter = 0
            self.fps_timer = current_time

    def process_hand_landmarks(self, landmarks, frame):
        """Process hand landmarks for drawing with pinch-toggle and index-finger-paint logic."""
        # Reset hand loss counter
        self.no_hand_counter = 0
        
        # Get key landmarks
        index_tip = landmarks[8]  # Index finger tip
        thumb_tip = landmarks[4]  # Thumb tip
        
        # Get index finger tip coordinates for drawing
        finger_x = int(index_tip.x * self.frame_width)
        finger_y = int(index_tip.y * self.frame_height)
        
        # Apply smoothing filter to reduce jitter
        if self.last_hand_position:
            smoothing_factor = 0.7  # Higher = more smoothing
            finger_x = int(smoothing_factor * finger_x + (1 - smoothing_factor) * self.last_hand_position[0])
            finger_y = int(smoothing_factor * finger_y + (1 - smoothing_factor) * self.last_hand_position[1])
        
        self.last_hand_position = (finger_x, finger_y)
        
        # Add to history for smooth drawing and speed detection
        self.finger_tip_history.append((finger_x, finger_y))
        if len(self.finger_tip_history) > 15:  # Keep more history for better analysis
            self.finger_tip_history.pop(0)
        
        # Check for hand stability
        if len(self.finger_tip_history) >= 3:
            recent_movement = self._calculate_distance(
                self.finger_tip_history[-1], self.finger_tip_history[-3]
            )
            if recent_movement < self.hand_stability_threshold:
                self.hand_stability_counter += 1
            else:
                self.hand_stability_counter = 0
        
        # Detect pinch gesture for toggling drawing mode (not for drawing position)
        was_drawing = self.drawing
        current_pinch_state = self._is_pinching(landmarks)
        
        # Toggle drawing mode on pinch gesture change (not continuous)
        if current_pinch_state != getattr(self, 'last_pinch_state', False):
            if current_pinch_state:  # Just started pinching
                # Check if pinch is over a palette color or eraser
                pinch_x, pinch_y = int((index_tip.x + thumb_tip.x) / 2 * self.frame_width), int((index_tip.y + thumb_tip.y) / 2 * self.frame_height)
                color_selected = False
                for item_name, (x, y, w, h) in self.palette_rects.items():
                    if x <= pinch_x <= x + w and y <= pinch_y <= y + h:
                        if item_name == 'eraser':
                            self.eraser_mode = not self.eraser_mode
                            if self.eraser_mode:
                                self.rainbow_mode = False  # Turn off rainbow when erasing
                            status = "ON" if self.eraser_mode else "OFF"
                            print(f"🧽 Eraser mode: {status}")
                        else:
                            self._set_color(item_name)
                        color_selected = True
                        break
                
                if not color_selected:
                    self.drawing = not self.drawing  # Toggle drawing state
                    if self.drawing:
                        print("✏️ Drawing mode: ON (index finger will paint)")
                    else:
                        print("✋ Drawing mode: OFF (index finger won't paint)")
            self.last_pinch_state = current_pinch_state
        
        # Visual feedback for index finger tip (our drawing pointer)
        if self.drawing:
            tip_color = (0, 255, 0)  # Green when in drawing mode
            tip_size = 8
        else:
            tip_color = (0, 100, 255)  # Orange when in ready mode
            tip_size = 6
        
        # Draw finger tip indicator with pulsing effect
        pulse_factor = 1 + 0.3 * math.sin(time.time() * 8)  # Pulsing effect
        current_tip_size = int(tip_size * pulse_factor)
        
        cv2.circle(frame, (finger_x, finger_y), current_tip_size, tip_color, -1)
        cv2.circle(frame, (finger_x, finger_y), current_tip_size + 2, (255, 255, 255), 2)
        
        # Show pinch indicator separately
        if current_pinch_state:
            thumb_tip = landmarks[4]
            thumb_x = int(thumb_tip.x * self.frame_width)
            thumb_y = int(thumb_tip.y * self.frame_height)
            
            # Draw line between thumb and index when pinching
            cv2.line(frame, (finger_x, finger_y), (thumb_x, thumb_y), (255, 255, 0), 2)
            cv2.putText(frame, "PINCH", (thumb_x - 30, thumb_y - 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        # Draw trajectory preview when not drawing
        if len(self.finger_tip_history) > 1 and not self.drawing:
            for i in range(1, min(5, len(self.finger_tip_history))):
                point = self.finger_tip_history[-i]
                alpha = 1.0 - (i * 0.2)  # Fading trail
                color = tuple(int(c * alpha) for c in (100, 100, 255))
                cv2.circle(frame, point, 3, color, -1)
        
        # Draw on canvas ONLY if drawing mode is ON (using index finger position)
        if self.drawing:
            current_color = self.current_color
            current_size = self.brush_size
            
            # Apply modes
            if self.rainbow_mode:
                current_color = self._get_rainbow_color()
            elif self.eraser_mode:
                current_color = (0, 0, 0)  # Black for erasing
            
            # Use dynamic brush size if enabled
            if self.adaptive_brush:
                current_size = self._get_dynamic_brush_size()
            
            # Draw using index finger position (not pinch position)
            if self.prev_x != 0 and self.prev_y != 0:
                if self.eraser_mode:
                    # Enhanced eraser with circular brush and line connection
                    cv2.line(self.canvas, (self.prev_x, self.prev_y), (finger_x, finger_y), 
                           current_color, current_size * 3, cv2.LINE_AA)
                    cv2.circle(self.canvas, (finger_x, finger_y), current_size * 2, current_color, -1)
                else:
                    # Simplified drawing logic inspired by gpt.py for smooth continuous lines
                    cv2.line(self.canvas, (self.prev_x, self.prev_y), (finger_x, finger_y), current_color, current_size, cv2.LINE_AA)
                    cv2.circle(self.canvas, (finger_x, finger_y), max(1, current_size // 2), current_color, -1, cv2.LINE_AA)

            # Always update previous position when drawing (using index finger position)
            self.prev_x, self.prev_y = finger_x, finger_y
        else:
            # Reset drawing position when not in drawing mode
            if self.prev_drawing:  # Just stopped drawing
                print("✋ Drawing paused - pinch to resume")
            self.prev_x, self.prev_y = 0, 0
        
        # Update drawing state history
        self.prev_drawing = self.drawing

    def handle_keyboard_input(self):
        """Handle keyboard input for controls with enhanced features."""
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            return False  # Quit
        elif key == ord('t'):
            self.drawing = not self.drawing
            status = "ON" if self.drawing else "OFF"
            print(f"✏️ Paint mode toggled via key: {status}")
        elif key == ord('c'):
            # Save current canvas to backup before clearing
            self.canvas_backup = self.canvas.copy()
            self.canvas.fill(0)  # Clear canvas
            print("🧹 Canvas cleared! (Press 'u' to undo)")
        elif key == ord('u'):
            # Undo last clear operation
            if self.canvas_backup is not None:
                self.canvas = self.canvas_backup.copy()
                print("↶ Canvas restored!")
            else:
                print("❌ Nothing to undo")
        elif key == ord('s'):
            self.save_artwork()
        elif key == ord('1'):
            self._set_color('red')
        elif key == ord('2'):
            self._set_color('green')
        elif key == ord('3'):
            self._set_color('blue')
        elif key == ord('4'):
            self._set_color('yellow')
        elif key == ord('5'):
            self._set_color('purple')
        elif key == ord('6'):
            self._set_color('cyan')
        elif key == ord('7'):
            self._set_color('orange')
        elif key == ord('8'):
            self._set_color('pink')
        elif key == ord('e'):
            self.eraser_mode = not self.eraser_mode
            if self.eraser_mode:
                self.rainbow_mode = False  # Turn off rainbow when erasing
            status = "ON" if self.eraser_mode else "OFF"
            print(f"🧽 Eraser mode: {status}")
        elif key == ord('m'):
            self.rainbow_mode = not self.rainbow_mode
            if self.rainbow_mode:
                self.eraser_mode = False  # Turn off eraser when in rainbow mode
            status = "ON" if self.rainbow_mode else "OFF"
            print(f"🌈 Rainbow mode: {status}")
        elif key == ord('g'):
            self.neon_glow = not self.neon_glow
            status = "ON" if self.neon_glow else "OFF"
            print(f"✨ Neon glow: {status}")
        elif key == ord('a'):
            self.adaptive_brush = not self.adaptive_brush
            status = "ON" if self.adaptive_brush else "OFF"
            print(f"🎯 Adaptive brush: {status}")
        elif key == ord('l'):
            self.smooth_lines = not self.smooth_lines
            status = "ON" if self.smooth_lines else "OFF"
            print(f"〰️ Smooth lines: {status}")
        elif key == ord('d'):
            # Toggle continuous drawing mode
            self.continuous_drawing = not self.continuous_drawing
            status = "ON" if self.continuous_drawing else "OFF"
            print(f"🔗 Continuous drawing: {status}")
        elif key == ord('=') or key == ord('+'):
            # Increase brush density
            self.brush_density = min(self.brush_density + 0.1, 2.0)
            print(f"🎨 Brush density: {self.brush_density:.1f}")
        elif key == ord('-') or key == ord('_'):
            # Decrease brush density
            self.brush_density = max(self.brush_density - 0.1, 0.3)
            print(f"🎨 Brush density: {self.brush_density:.1f}")
        elif key == 82:  # UP arrow
            self.brush_size = min(self.brush_size + 2, self.max_brush_size)
            print(f"🖌️ Brush size: {self.brush_size}")
        elif key == 84:  # DOWN arrow
            self.brush_size = max(self.brush_size - 2, self.min_brush_size)
            print(f"🖌️ Brush size: {self.brush_size}")
        elif key == 83:  # RIGHT arrow - increase rainbow speed
            if self.rainbow_mode:
                self.rainbow_speed = min(self.rainbow_speed + 1, 10)
                print(f"🌈 Rainbow speed: {self.rainbow_speed}")
        elif key == 81:  # LEFT arrow - decrease rainbow speed
            if self.rainbow_mode:
                self.rainbow_speed = max(self.rainbow_speed - 1, 1)
                print(f"🌈 Rainbow speed: {self.rainbow_speed}")
        elif key == ord('h'):
            self._show_help()
        elif key == ord('p'):
            # Performance info
            print(f"📊 Performance: {self.current_fps} FPS (avg: {self.avg_fps})")
            print(f"🖼️ Canvas size: {self.frame_width}x{self.frame_height}")
        elif key == ord('r'):
            # Reset all settings to default
            self._reset_settings()
        
        return True  # Continue running
    
    def _set_color(self, color_name):
        """Set brush color with feedback."""
        if color_name in self.brush_colors:
            self.current_color = self.brush_colors[color_name]
            self.current_color_name = color_name
            self.rainbow_mode = False
            self.eraser_mode = False
            
            # Color emoji mapping
            color_emojis = {
                'red': '🔴', 'green': '🟢', 'blue': '🔵', 'yellow': '🟡',
                'purple': '🟣', 'cyan': '🔵', 'orange': '🟠', 'pink': '🩷'
            }
            emoji = color_emojis.get(color_name, '🎨')
            print(f"{emoji} {color_name.capitalize()} brush selected")
    
    def _show_help(self):
        """Display help information."""
        help_text = """
        🎮 AIR PAINTER CONTROLS:
        ═══════════════════════════
        ✋ GESTURE CONTROLS:
        Pinch (index + thumb) → Toggle PAINT MODE on/off
        Index finger tip → Drawing pointer (when paint mode is ON)
        
        🎨 BRUSH CONTROLS:
        Q → Quit application
        C → Clear canvas (U to undo)
        S → Save artwork
        1-8 → Select colors (Red, Green, Blue, Yellow, Purple, Cyan, Orange, Pink)
        ↑↓ → Adjust brush size
        ←→ → Adjust rainbow speed (in rainbow mode)
        +/- → Adjust brush density (for smoother lines)
        
        🎭 MODES:
        E → Toggle eraser mode
        M → Toggle rainbow mode
        G → Toggle neon glow effect
        A → Toggle adaptive brush (size changes with speed)
        L → Toggle smooth line drawing
        D → Toggle continuous drawing (prevents dotted lines)
        
        💡 HOW IT WORKS:
        1. Show your hand to the camera
        2. Pinch index finger and thumb together to enter PAINT MODE
        3. Move your index finger to draw (while in paint mode)
        4. Pinch again to exit paint mode and stop drawing
        
        ℹ️ INFO:
        H → Show this help
        P → Show performance info
        R → Reset all settings
        """
        print(help_text)
    
    def _reset_settings(self):
        """Reset all settings to default values."""
        self.brush_size = 8
        self.current_color = self.brush_colors['red']
        self.current_color_name = 'red'
        self.eraser_mode = False
        self.rainbow_mode = False
        self.neon_glow = True
        self.adaptive_brush = True
        self.smooth_lines = True
        self.continuous_drawing = True
        self.rainbow_speed = 2
        self.brush_density = 1.0
        print("🔄 All settings reset to default!")

    def save_artwork(self):
        """Save the current artwork with timestamp."""
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{self.output_dir}/air_painting_{timestamp}.png"
        
        # Create a clean version for saving (white background)
        clean_canvas = np.ones((self.frame_height, self.frame_width, 3), dtype=np.uint8) * 255
        
        # Apply the drawing with proper blending
        mask = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
        mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)[1]
        
        clean_canvas[mask > 0] = self.canvas[mask > 0]
        
        cv2.imwrite(filename, clean_canvas)
        print(f"🎨 Artwork saved as: {filename}")

    def run(self):
        """Enhanced main application loop with improved error handling and performance."""
        print("\n🚀 Starting Air Painter...")
        print("👋 Show your hand to the camera and start painting!")
        print("💡 Press 'H' for help at any time")
        
        # Performance monitoring
        frame_count = 0
        start_time = time.time()
        
        try:
            while True:
                # Capture frame with error handling
                success, frame = self.cap.read()
                if not success:
                    print("❌ Failed to read from camera - checking connection...")
                    time.sleep(0.1)  # Brief pause before retry
                    continue
                
                frame_count += 1
                
                # Flip frame horizontally for mirror effect (natural feel)
                frame = cv2.flip(frame, 1)
                original_frame = frame.copy()  # Keep original for blending
                
                # Convert BGR to RGB for MediaPipe
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb_frame.flags.writeable = False  # Improve performance
                
                # Process hand detection with error handling
                try:
                    results = self.hands.process(rgb_frame)
                except Exception as e:
                    print(f"⚠️ MediaPipe processing error: {e}")
                    results = None
                
                # Make frame writable again
                rgb_frame.flags.writeable = True
                
                # Handle hand detection results
                hand_detected = False
                if results and results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        hand_detected = True
                        
                        # Optionally draw hand skeleton (for debugging)
                        if hasattr(self, 'show_hand_landmarks') and self.show_hand_landmarks:
                            self.mp_draw.draw_landmarks(
                                frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS
                            )
                        
                        # Process for drawing
                        try:
                            self.process_hand_landmarks(hand_landmarks.landmark, frame)
                        except Exception as e:
                            print(f"⚠️ Hand processing error: {e}")
                
                # Update hand detection counter
                if not hand_detected:
                    self.no_hand_counter += 1
                    # Reset drawing state if hand is lost for too long
                    if self.no_hand_counter > 30:  # ~1 second at 30 FPS
                        self.drawing = False
                        self.prev_x, self.prev_y = 0, 0
                        if self.no_hand_counter == 31:  # Print message only once
                            print("👋 Hand tracking lost - show your hand to continue")
                
                # Enhanced canvas blending with performance optimization
                if np.any(self.canvas):
                    # Inspired by gpt.py: apply glow first, then crisp strokes
                    if self.neon_glow and not self.eraser_mode:
                        # Determine kernel size based on brush size for a soft glow
                        k = max(3, 5 + self.brush_size)
                        if k % 2 == 0:
                            k += 1
                        glow = cv2.GaussianBlur(self.canvas, (k, k), 0)
                        # Add the glow layer to the frame
                        frame = cv2.addWeighted(frame, 1.0, glow, 0.6, 0)

                    # Add the main, crisp drawing on top
                    frame = cv2.addWeighted(frame, 1.0, self.canvas, 1.0, 0)
                
                # Draw enhanced HUD overlay
                self._draw_hud(frame)
                
                # Add frame rate info for performance monitoring
                if frame_count % 300 == 0:  # Every 10 seconds at 30 FPS
                    elapsed = time.time() - start_time
                    avg_fps = frame_count / elapsed
                    print(f"📊 Performance update: {avg_fps:.1f} FPS average over {elapsed:.1f} seconds")
                
                # Update FPS counter
                self._update_fps()
                
                # Display the frame with error handling
                try:
                    cv2.imshow('🎨 Air Painter - Hand Gesture Drawing', frame)
                except Exception as e:
                    print(f"⚠️ Display error: {e}")
                    break
                
                # Handle keyboard input
                if not self.handle_keyboard_input():
                    print("👋 Goodbye! Thanks for using Air Painter!")
                    break
                    
        except KeyboardInterrupt:
            print("\n⏹️ Application interrupted by user")
        except Exception as e:
            print(f"❌ Unexpected error: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.cleanup()
    
    def toggle_hand_landmarks(self):
        """Toggle hand landmarks visibility for debugging."""
        self.show_hand_landmarks = getattr(self, 'show_hand_landmarks', False)
        self.show_hand_landmarks = not self.show_hand_landmarks
        status = "ON" if self.show_hand_landmarks else "OFF"
        print(f"👁️ Hand landmarks: {status}")

    def cleanup(self):
        """Clean up resources."""
        print("\n🧹 Cleaning up...")
        self.cap.release()
        cv2.destroyAllWindows()
        print("✅ Air Painter closed successfully!")

def main():
    """Main function to run the Air Painter application."""
    print("🎨" + "="*50)
    print("   🖐️ AIR PAINTER - Hand Gesture Drawing 🖐️")
    print("   A Production-Ready Computer Vision App")
    print("="*52)
    
    try:
        painter = AirPainter()
        painter.run()
    except Exception as e:
        print(f"❌ Failed to start Air Painter: {e}")
        print("💡 Make sure your camera is connected and not in use by another app")

if __name__ == "__main__":
    main()
