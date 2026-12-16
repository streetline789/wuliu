#!/usr/bin/env bash
set -eo pipefail
source /opt/ros/humble/setup.bash
source /root/interbotix_ws/install/setup.bash
OUT="/app/aloha_data/parcel_sorting/_cam_preview"
mkdir -p "$OUT"
rm -f "$OUT"/*.jpg

capture_one() {
    local NAME="$1"
    local SERIAL="$2"
    local IS_D435="$3"
    echo "=== Capturing $NAME (serial=$SERIAL, d435=$IS_D435) ==="
    if [ "$IS_D435" = "1" ]; then
        ros2 run realsense2_camera realsense2_camera_node --ros-args \
            -r __node:=preview_cam -r __ns:="/${NAME}" \
            -p "serial_no:='${SERIAL}'" \
            -p enable_color:=true -p enable_depth:=false -p enable_infra:=false -p enable_infra1:=false -p enable_infra2:=false \
            -p rgb_camera.color_profile:=640,480,30 \
            -p rgb_camera.enable_auto_exposure:=false \
            -p rgb_camera.exposure:=260 -p rgb_camera.gain:=84 -p rgb_camera.power_line_frequency:=1 \
            >/tmp/cam_${NAME}.log 2>&1 &
    else
        ros2 run realsense2_camera realsense2_camera_node --ros-args \
            -r __node:=preview_cam -r __ns:="/${NAME}" \
            -p "serial_no:='${SERIAL}'" \
            -p enable_color:=true -p enable_depth:=false -p enable_infra:=false -p enable_infra1:=false -p enable_infra2:=false \
            -p depth_module.color_profile:=640,480,30 \
            -p depth_module.enable_auto_exposure:=false \
            -p depth_module.exposure:=28000 -p depth_module.gain:=30 \
            >/tmp/cam_${NAME}.log 2>&1 &
    fi
    local PID=$!

    python3 - "$NAME" "$OUT" <<'PY'
import sys, time, cv2, numpy as np, rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

name, out_dir = sys.argv[1], sys.argv[2]
rclpy.init()
node = Node("grab_" + name)
bridge = CvBridge()
frames = []

def cb(msg):
    frames.append(bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8"))

subs = []
for suffix in ("color/image_rect_raw", "color/image_raw"):
    t = f"/{name}/preview_cam/{suffix}"
    for rel in (ReliabilityPolicy.RELIABLE, ReliabilityPolicy.BEST_EFFORT):
        q = QoSProfile(reliability=rel, history=HistoryPolicy.KEEP_LAST, depth=1)
        subs.append(node.create_subscription(Image, t, cb, q))

t0 = time.time()
while time.time() - t0 < 8.0 and len(frames) < 5:
    rclpy.spin_once(node, timeout_sec=0.05)

if frames:
    img = frames[-1]
    out = f"{out_dir}/{name}.jpg"
    cv2.imwrite(out, img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    print(f"  OK {name}: got {len(frames)} frames, shape={img.shape}, mean_luma={gray.mean():.1f}, clipped>=250={float(np.mean(gray>=250)*100):.2f}%")
else:
    print(f"  FAIL {name}: no frames received in 8s")
node.destroy_node()
rclpy.shutdown()
PY
    pkill -f "__node:=[p]review_cam" 2>/dev/null || true; kill "$PID" 2>/dev/null || true
    wait "$PID" 2>/dev/null || true
    sleep 0.5
}

capture_one camera_high 427622272971 0
capture_one camera_low 405622072949 1
capture_one camera_wrist_left 427622271497 0
capture_one camera_wrist_right 427622270353 0

python3 - "$OUT" <<'PY'
import os, sys, cv2, numpy as np
out_dir = sys.argv[1]
order = [
    ("camera_high", "camera_high (D405 top, exp=28000 g=30)"),
    ("camera_low", "camera_low (D435F wide, exp=260 g=84)"),
    ("camera_wrist_left", "camera_wrist_left (D405, exp=28000 g=30)"),
    ("camera_wrist_right", "camera_wrist_right (D405, exp=28000 g=30)"),
]
tiles = []
for name, label in order:
    p = f"{out_dir}/{name}.jpg"
    if os.path.exists(p):
        img = cv2.imread(p)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        stat = f"luma={gray.mean():.0f} clip={np.mean(gray>=250)*100:.1f}%"
    else:
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        stat = "MISSING"
    cv2.rectangle(img, (0, 0), (640, 34), (0, 0, 0), -1)
    cv2.putText(img, f"{label} | {stat}", (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 255), 1, cv2.LINE_AA)
    tiles.append(img)
grid = np.vstack([np.hstack([tiles[0], tiles[1]]), np.hstack([tiles[2], tiles[3]])])
cv2.imwrite(f"{out_dir}/four_cameras_grid.jpg", grid, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
print("Saved four_cameras_grid.jpg:", grid.shape)
PY
