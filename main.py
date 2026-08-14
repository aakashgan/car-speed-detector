import cv2 as cv
import numpy as np
from ultralytics import YOLO
import json


def estimate_crossing_time(previous_y, current_y, line_y, current_frame, fps):
    """Estimate the exact line-crossing time between two video frames."""
    movement = current_y - previous_y

    if movement == 0:
        return current_frame / fps

    fraction = (line_y - previous_y) / movement
    fraction = max(0.0, min(1.0, float(fraction)))

    crossing_frame = (current_frame - 1) + fraction
    return crossing_frame / fps


# -----------------------------
# 1. Open video
# -----------------------------

cap = cv.VideoCapture("videos/Brasil2.mp4")

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()


# -----------------------------
# 2. Read first frame for calibration
# -----------------------------

ret, first_frame = cap.read()

if not ret:
    print("Error: Could not read the first frame.")
    cap.release()
    exit()


# Keep one clean copy and one copy for drawing calibration points
clean_first_frame = first_frame.copy()
calibration_frame = first_frame.copy()

points = []


# -----------------------------
# 3. Mouse click function
# -----------------------------

def mouse_click(event, x, y, flags, param):
    if event == cv.EVENT_LBUTTONDOWN and len(points) < 4:
        points.append((x, y))

        print(f"Point {len(points)}: ({x}, {y})")

        # Draw clicked point
        cv.circle(
            calibration_frame,
            (x, y),
            7,
            (0, 0, 255),
            -1
        )

        # Label clicked point
        cv.putText(
            calibration_frame,
            str(len(points)),
            (x + 10, y - 10),
            cv.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

        # Connect current point to previous point
        if len(points) > 1:
            cv.line(
                calibration_frame,
                points[-2],
                points[-1],
                (0, 255, 0),
                2
            )

        # Close the four-point shape
        if len(points) == 4:
            cv.line(
                calibration_frame,
                points[3],
                points[0],
                (0, 255, 0),
                2
            )

        cv.imshow("Select Road", calibration_frame)


# -----------------------------
# 4. Select four road points
# -----------------------------

cv.imshow("Select Road", calibration_frame)
cv.setMouseCallback("Select Road", mouse_click)

print("Click the road corners in this order:")
print("1. Top-left")
print("2. Top-right")
print("3. Bottom-right")
print("4. Bottom-left")
print("Press q to quit.")

while len(points) < 4:
    key = cv.waitKey(1) & 0xFF

    if key == ord("q"):
        cap.release()
        cv.destroyAllWindows()
        exit()

cv.destroyWindow("Select Road")

print("Selected points:", points)


# -----------------------------
# 5. Create perspective transform
# -----------------------------

source_points = np.float32(points)

bird_width = 800
bird_height = 1000

destination_points = np.float32([
    [0, 0],
    [bird_width - 1, 0],
    [bird_width - 1, bird_height - 1],
    [0, bird_height - 1]
])

perspective_matrix = cv.getPerspectiveTransform(
    source_points,
    destination_points
)


# Preview the bird's-eye transformation
preview_bird_view = cv.warpPerspective(
    clean_first_frame,
    perspective_matrix,
    (bird_width, bird_height)
)

cv.imshow("Calibration Preview", preview_bird_view)

print("Press any key to begin YOLO tracking.")
cv.waitKey(0)
cv.destroyWindow("Calibration Preview")


# -----------------------------
# 6. Reset video to first frame
# -----------------------------

cap.set(cv.CAP_PROP_POS_FRAMES, 0)


# -----------------------------
# 7. Load YOLO model
# -----------------------------

model = YOLO("yolo11n.pt")
print(model.names)


# -----------------------------
# 8. Speed measurement settings
# -----------------------------

# Positions of the measurement lines in the bird's-eye image
line_1_y = 300
line_2_y = 700


# Arbitrary assumed length of the entire bird's-eye road
#
# This means we are pretending that the road section from
# y = 0 to y = 1000 represents 12 meters.
assumed_road_length_meters = 12.0


# Convert bird's-eye pixels into estimated meters
meters_per_pixel = assumed_road_length_meters / bird_height


# Automatically calculate the distance between the two lines
line_distance_pixels = abs(line_2_y - line_1_y)

distance_meters = line_distance_pixels * meters_per_pixel


print("Bird-view scale:", meters_per_pixel, "meters per pixel")
print("Line distance in pixels:", line_distance_pixels)
print("Estimated line distance:", distance_meters, "meters")


# Store crossing information
line_1_crossings = {}
line_2_crossings = {}

previous_positions = {}
vehicle_speeds = {}

events = []

frame_number = 0

fps = cap.get(cv.CAP_PROP_FPS)

if fps <= 0:
    print("Error: Invalid video FPS.")
    cap.release()
    cv.destroyAllWindows()
    exit()

print("Video FPS:", fps)


# -----------------------------
# 9. Process video
# -----------------------------

while True:
    ret, frame = cap.read()

    if not ret:
        print("End of video.")
        break

    frame_number += 1


    # Run YOLO vehicle tracking
    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        classes=[2, 3, 5, 7],
        conf=0.2,
        iou=0.5,
        imgsz=960,
        verbose=False
    )


    # Create frame with YOLO boxes and IDs
    annotated_frame = results[0].plot()


    # Create bird's-eye version of current frame
    bird_view = cv.warpPerspective(
        frame,
        perspective_matrix,
        (bird_width, bird_height)
    )


    # Draw Line 1
    cv.line(
        bird_view,
        (0, line_1_y),
        (bird_width - 1, line_1_y),
        (255, 0, 0),
        3
    )

    cv.putText(
        bird_view,
        "Line 1",
        (20, line_1_y - 10),
        cv.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 0, 0),
        2
    )


    # Draw Line 2
    cv.line(
        bird_view,
        (0, line_2_y),
        (bird_width - 1, line_2_y),
        (0, 255, 0),
        3
    )

    cv.putText(
        bird_view,
        "Line 2",
        (20, line_2_y - 10),
        cv.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )


    boxes = results[0].boxes


    # Only continue if YOLO found tracked vehicles
    if boxes is not None and boxes.id is not None:
        coordinates = boxes.xyxy.cpu().numpy()
        tracking_ids = boxes.id.int().cpu().tolist()
        class_ids = boxes.cls.int().cpu().tolist()


        # ---------------------------------
        # Vehicle loop
        # ---------------------------------

        for box, track_id, cls_id in zip(coordinates, tracking_ids, class_ids):
            x1, y1, x2, y2 = box

            class_name = model.names[cls_id]

            # Bottom-center point of bounding box
            vehicle_x = (x1 + x2) / 2
            vehicle_y = y2


            # Format the point for perspectiveTransform
            original_point = np.array(
                [[[vehicle_x, vehicle_y]]],
                dtype=np.float32
            )


            # Transform vehicle position into bird's-eye coordinates
            transformed_point = cv.perspectiveTransform(
                original_point,
                perspective_matrix
            )

            bird_x = int(transformed_point[0][0][0])
            bird_y = int(transformed_point[0][0][1])


            # ---------------------------------
            # Check line crossings
            # ---------------------------------

            if track_id in previous_positions:
                previous_y = previous_positions[track_id]


                # Vehicle crossed Line 1 in either direction
                crossed_line_1 = (
                    previous_y < line_1_y <= bird_y
                    or previous_y > line_1_y >= bird_y
                )


                # Vehicle crossed Line 2 in either direction
                crossed_line_2 = (
                    previous_y < line_2_y <= bird_y
                    or previous_y > line_2_y >= bird_y
                )


                # Save Line 1 crossing time in seconds
                if (
                    crossed_line_1
                    and track_id not in line_1_crossings
                ):
                    crossing_time_1 = estimate_crossing_time(
                        previous_y,
                        bird_y,
                        line_1_y,
                        frame_number,
                        fps
                    )

                    line_1_crossings[track_id] = crossing_time_1

                    print(
                        f"Vehicle {track_id} crossed Line 1 "
                        f"at {crossing_time_1:.3f} seconds"
                    )


                # Save Line 2 crossing time in seconds
                if (
                    crossed_line_2
                    and track_id not in line_2_crossings
                ):
                    crossing_time_2 = estimate_crossing_time(
                        previous_y,
                        bird_y,
                        line_2_y,
                        frame_number,
                        fps
                    )

                    line_2_crossings[track_id] = crossing_time_2

                    print(
                        f"Vehicle {track_id} crossed Line 2 "
                        f"at {crossing_time_2:.3f} seconds"
                    )


                    # Calculate speed if it previously crossed Line 1
                    if track_id in line_1_crossings:
                        start_time = line_1_crossings[track_id]
                        end_time = line_2_crossings[track_id]

                        elapsed_time = abs(end_time - start_time)

                        if elapsed_time > 0:
                            speed_mps = (
                                distance_meters / elapsed_time
                            )

                            speed_mph = speed_mps * 2.23694

                            vehicle_speeds[track_id] = speed_mph

                            events.append({
                                "track_id": track_id,
                                "vehicle_class": class_name,
                                "start_time": start_time,
                                "end_time": end_time,
                                "speed_mph": speed_mph,
                            })

                            print(
                                f"Vehicle {track_id}: "
                                f"{elapsed_time:.3f} seconds, "
                                f"{speed_mph:.1f} mph estimated"
                            )


            # Current position becomes previous position next frame
            previous_positions[track_id] = bird_y


            # ---------------------------------
            # Display speed on original frame
            # ---------------------------------

            if track_id in vehicle_speeds:
                speed_text = f"Est. {vehicle_speeds[track_id]:.1f} mph"

                text_y = max(int(y1) - 10, 20)

                cv.putText(
                    annotated_frame,
                    speed_text,
                    (int(x1), text_y),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )


            # Draw bottom-center point on original image
            cv.circle(
                annotated_frame,
                (int(vehicle_x), int(vehicle_y)),
                6,
                (0, 255, 255),
                -1
            )


            # ---------------------------------
            # Draw vehicle in bird's-eye view
            # ---------------------------------

            if (
                0 <= bird_x < bird_width
                and 0 <= bird_y < bird_height
            ):
                cv.circle(
                    bird_view,
                    (bird_x, bird_y),
                    8,
                    (0, 0, 255),
                    -1
                )

                cv.putText(
                    bird_view,
                    f"ID {track_id}",
                    (bird_x + 10, bird_y - 10),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2
                )


                # Display speed beside the transformed point
                if track_id in vehicle_speeds:
                    cv.putText(
                        bird_view,
                        f"{vehicle_speeds[track_id]:.1f} mph",
                        (bird_x + 10, bird_y + 20),
                        cv.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )


    # Show video windows
    cv.imshow("YOLO Tracking", annotated_frame)
    cv.imshow("Bird's Eye Tracking", bird_view)


    key = cv.waitKey(1) & 0xFF

    if key == ord("q"):
        break


# -----------------------------
# 10. Cleanup
# -----------------------------

cap.release()
cv.destroyAllWindows()






with open("events.json", "w") as f:
    json.dump(events, f, indent=2)