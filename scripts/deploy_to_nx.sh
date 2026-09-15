#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# ============================================================
# deploy_to_nx.sh — 一键部署 G1D_Arm_isaac_RL_ws 部署物到 NX 并编译
#
# 用法:
#   cd ~/G1D_Arm_isaac_RL_ws
#   bash scripts/deploy_to_nx.sh
#
# 流程:
#   1. 本地编译 g1_arm_controller_rl（sim 模式，验证 C++ 无编译错误）
#   2. 检查 NX 连通（ssh g1-robot 免密）
#   3. rsync 部署物 → NX 嵌套工作区
#      src/g1_arm_controller_rl/ 整包 + models/ 的 onnx + deploy_cfg.json
#   4. NX 端编译 real 模式（-DG1_REAL_ROBOT=ON，链接 Unitree SDK2）
#
# 同步目标: /home/unitree/qs_arm_vision/src/G1D_Arm_isaac_RL_ws
#  （NX 嵌套工作区，与现役双臂栈 g1_d_arm_controller 互不干扰）
#
# 本机编译 = sim 模式：开发机无 unitree_sdk2 头文件，CMakeLists 注释明确
# 开发机 (sim only) → 不加 -DG1_REAL_ROBOT。真机能力在 NX real 编译验证。
#
# 前置条件:
#   - ~/.ssh/config 中 g1-robot 免密登录
#   - NX 上已装 Unitree SDK2 + ros-foxy-rmw-cyclonedds-cpp
# ============================================================

set -e

NX_ALIAS="${NX_ALIAS:-g1-robot}"
NX_WS="${NX_WS:-/home/unitree/qs_arm_vision}"
REMOTE_RLWS="${NX_ALIAS}:${NX_WS}/src/G1D_Arm_isaac_RL_ws"
LOCAL_WS="$(cd "$(dirname "$0")/.." && pwd)"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo_progress()  { echo -e "${GREEN}=== $1${NC}"; }
echo_warn()      { echo -e "${YELLOW}[WARN] $1${NC}"; }
echo_error()     { echo -e "${RED}[ERROR] $1${NC}"; }

# ============================================================
# 0. 契约脚本一致性校验（训练侧/部署侧各一份，须逐字节相同）
# ============================================================
echo_progress "Step 0/4: 校验契约脚本一致性..."

for f in deploy_contract.py rl_policy_node.py target_publisher.py; do
    train_side="${LOCAL_WS}/src/g1d_rl/deploy/${f}"
    deploy_side="${LOCAL_WS}/src/g1_arm_controller_rl/scripts/${f}"
    if ! cmp -s "${train_side}" "${deploy_side}"; then
        echo_error "契约脚本不一致: ${f}"
        echo "  训练侧: ${train_side}"
        echo "  部署侧: ${deploy_side}"
        echo "  修复: cp <训练侧> <部署侧>（定义源在 src/g1d_rl/deploy/）"
        exit 1
    fi
done
echo "   契约三脚本一致 ✅"

# ============================================================
# 1. 本地编译（sim 模式，确认 C++ 无编译错误）
# ============================================================
echo_progress "Step 1/4: 本地编译 g1_arm_controller_rl（sim 模式）..."

# 必须 source ROS2 Humble；非交互 shell 不读 ~/.bashrc，RMW 显式指定
source /opt/ros/humble/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
source "${LOCAL_WS}/install/setup.bash" 2>/dev/null || true

# 本机无 unitree_sdk2，sim 模式编译（默认 OFF）即验证 rosidl/C++/链接全链路
# --base-paths src/g1_arm_controller_rl：src/setup.py（g1d_rl pip 包）会让 colcon
# 把 src/ 判定为 python 包根，递归跳过同目录兄弟包；显式 base 只发现本包
colcon build \
    --base-paths src/g1_arm_controller_rl \
    --packages-select g1_arm_controller_rl || {
    echo_error "本地编译失败，请先修复错误"
    exit 1
}
echo "   本地编译通过 ✅"

# ============================================================
# 2. 检查 SSH 连通性
# ============================================================
echo_progress "Step 2/4: 检查 NX 连接..."

if ! ssh -o ConnectTimeout=5 "${NX_ALIAS}" "echo ok" &>/dev/null; then
    echo_error "无法连接到 ${NX_ALIAS}，请确认:"
    echo "  - NX 是否开机"
    echo "  - ~/.ssh/config 中 g1-robot 配置是否正确"
    echo "  - 网络是否在同一子网"
    exit 1
fi
echo "   NX 连接正常 ✅"

# ============================================================
# 3. rsync 部署物 → NX
# ============================================================
echo_progress "Step 3/4: rsync 部署物 → NX..."

# 关键同步项:
#   - src/g1_arm_controller_rl/ 整包 → 部署包（C++ 源码 + launch + scripts/ 契约三脚本
#     + smoke_action_arrival.py + urdf/meshes/config，--delete 保证与本地一致）
#   - models/*.onnx + *_deploy_cfg.json → RL 策略模型 + 契约 json
# 排除: 编译产物/缓存/日志（NX 端 colcon 会重建自己的 build/install/log）
if [ ! -f "${LOCAL_WS}/models/g1d_arm_reach_policy.onnx" ]; then
    echo_error "本机 models/g1d_arm_reach_policy.onnx 不存在，先 python src/g1d_rl/deploy/policy_export.py 导出"
    exit 1
fi

rsync -avz --delete \
    --exclude='__pycache__' \
    --exclude='*.pyc' \
    --exclude='build/' \
    --exclude='install/' \
    --exclude='log/' \
    "${LOCAL_WS}/src/g1_arm_controller_rl/" \
    "${REMOTE_RLWS}/src/g1_arm_controller_rl/"

rsync -avz \
    "${LOCAL_WS}/models/g1d_arm_reach_policy.onnx" \
    "${REMOTE_RLWS}/models/"

if [ -f "${LOCAL_WS}/models/g1d_arm_reach_policy_deploy_cfg.json" ]; then
    rsync -avz \
        "${LOCAL_WS}/models/g1d_arm_reach_policy_deploy_cfg.json" \
        "${REMOTE_RLWS}/models/"
else
    echo_warn "deploy_cfg.json 不存在，仅同步 onnx（契约索引未更新）"
fi

echo "   rsync 完成 ✅"

# 确认关键文件到位
ssh "${NX_ALIAS}" "
    test -f ${NX_WS}/src/G1D_Arm_isaac_RL_ws/models/g1d_arm_reach_policy.onnx && echo '  onnx 模型 ✅'
    test -f ${NX_WS}/src/G1D_Arm_isaac_RL_ws/src/g1_arm_controller_rl/scripts/deploy_contract.py && echo '  deploy_contract.py ✅'
    test -f ${NX_WS}/src/G1D_Arm_isaac_RL_ws/src/g1_arm_controller_rl/scripts/rl_policy_node.py && echo '  rl_policy_node.py ✅'
" || {
    echo_warn "关键文件检查失败，请确认 NX 上路径"
}

# ============================================================
# 4. NX 端编译（real 模式，G1_REAL_ROBOT=ON）
# ============================================================
echo_progress "Step 4/4: NX 端编译（real 模式）..."

# Foxy + CycloneDDS + Unitree SDK2。非交互 ssh 不读 ~/.bashrc，
# RMW 必须显式指定（LD_LIBRARY_PATH=/usr/local/lib 是运行期需求，编译不需要）
ssh "${NX_ALIAS}" bash -s << 'ENDSSH'
set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
NC='\033[0m'

NX_WS="/home/unitree/qs_arm_vision"
RLWS="${NX_WS}/src/G1D_Arm_isaac_RL_ws"

# Foxy 环境
source /opt/ros/foxy/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp

# 若有之前编译产物，source 之
if [ -f "${RLWS}/install/setup.bash" ]; then
    source "${RLWS}/install/setup.bash"
fi

cd "${RLWS}"

echo "   清理旧 build..."
rm -rf "build/g1_arm_controller_rl" "install/g1_arm_controller_rl"

echo "   开始 colcon build（real 模式）..."
colcon build \
    --base-paths src/g1_arm_controller_rl \
    --packages-select g1_arm_controller_rl \
    --cmake-args -DG1_REAL_ROBOT=ON \
    --event-handlers console_direct+ || {
    echo -e "${RED}[ERROR] NX 编译失败${NC}"
    echo ""
    echo "常见原因:"
    echo "  1. Unitree SDK2 头文件/库未找到 → 确认 /home/unitree/unitree_sdk2 存在"
    echo "  2. CycloneDDS 未安装 → apt install ros-foxy-rmw-cyclonedds-cpp"
    echo "  3. python 污染 → conda deactivate（conda base py3.13 会抢 python3）"
    echo ""
    echo "查看完整日志: ssh ${NX_ALIAS} 'cat ${RLWS}/log/latest_build/g1_arm_controller_rl/stdout_stderr.log'"
    exit 1
}

echo -e "${GREEN}   NX 编译完成 ✅${NC}"
ENDSSH

echo ""
echo_progress "============================================"
echo_progress " 部署完成！"
echo_progress "============================================"
echo ""
echo " NX 端启动（部署链整栈）："
echo "   ssh ${NX_ALIAS}"
echo "   conda deactivate                                        # 防 conda py3.13 抢 python3"
echo "   source ~/qs_arm_vision/src/G1D_Arm_isaac_RL_ws/install/setup.bash"
echo "   export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp            # 等价交互登录（.bashrc）"
echo "   export LD_LIBRARY_PATH=/usr/local/lib:\$LD_LIBRARY_PATH  # SDK2 libddsc 运行库"
echo ""
echo "   # ① 先初始化准备位（必做！上电后手臂下垂奇异，直接发远目标轨迹质量差）"
echo "   ros2 topic pub --once /target_pose geometry_msgs/msg/PoseStamped \\"
echo "     \"{header: {frame_id: torso_link}, \\"
echo "       pose: {position: {x: 0.28, y: 0.15, z: 0.20}, \\"
echo "       orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}}}\""
echo ""
echo "   # ② 到位后再发实际工作目标（单位四元数 = 手指朝前），或走 /arm_move action："
echo "   ros2 action send_goal /arm_move g1_arm_controller_rl/action/ArmMove \\"
echo "     \"{target_pose: {header: {frame_id: torso_link}, pose: {position: {x: 0.30, y: 0.25, z: 0.20}, \\"
echo "       orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}}}}\""
echo ""
echo " 验证链路:"
echo "   # NX 上"
echo "   ros2 topic echo /planned_joint_trajectory_L  # rl_policy_node 发布的轨迹"
echo "   ros2 topic echo /joint_states                # robot_interface_node 发布的真实关节状态"
echo ""
echo " 排查 DDS:"
echo "   # 两机确认 CycloneDDS 一致 + 同一子网；NX 偶发段错误先查 Slamware 是否换域"
echo "   ssh ${NX_ALIAS} 'echo \$RMW_IMPLEMENTATION'"
echo "   echo \$RMW_IMPLEMENTATION"