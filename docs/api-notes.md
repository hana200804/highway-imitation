# Kiểm tra API HighwayEnv

## Cài đặt và chạy lại

Các lệnh dưới đây đã được kiểm tra trên Linux x86-64 với Python 3.12.15. `requirements.txt`
ghim phiên bản thư viện. Cấu hình `uv` trong `pyproject.toml` lấy riêng PyTorch từ chỉ mục wheel
CPU chính thức. [Hướng dẫn cấu hình chỉ mục PyTorch với uv](https://docs.astral.sh/uv/guides/integration/pytorch/)

```bash
uv venv --python 3.12
uv pip install -r requirements.txt -e ".[dev]"
source .venv/bin/activate
python scripts/inspect_env.py
pytest -q -m smoke
```

## Quan sát và bước thời gian

`highway-v0` tạo đường cao tốc thẳng với bốn làn theo cấu hình cơ sở. Mỗi lần `reset(seed=...)`
trả về quan sát đầu tiên và một từ điển thông tin. `Kinematics` trả về mảng `float32` có dạng
`(5, 5)`. Hàng đầu tiên dành cho xe chính (ego), bốn hàng còn lại dành cho các xe lân cận.
`presence` bằng 0 ở các hàng đệm. Với `absolute: false`, vị trí và vận tốc của xe lân cận
được tính bằng cách trừ các giá trị tương ứng của ego, theo trục tọa độ của mô phỏng.
Hàng của ego vẫn dùng tọa độ tuyệt đối. `normalize: false` giữ vị trí theo mét và vận tốc
theo m/s.

Mặc định của thư viện là mô phỏng 15 Hz và trả quan sát ở 1 Hz. Cấu hình cơ sở giữ mô phỏng
ở 15 Hz và tăng tần số lấy quan sát lên 5 Hz. Mỗi lần `env.step(...)` chạy ba bước vật lý,
mỗi bước dài 1/15 giây. Hai khung quan sát kế tiếp cách nhau 0,2 giây (`sequence.dt`), là
khoảng thời gian dùng cho chuỗi đầu vào K=5 khung và đầu ra N=10 điểm.

## Chạy ego bằng IDM/MOBIL

Mã cài đặt trong `.venv/lib/python3.12/site-packages/highway_env/` cho thấy
`envs/highway_env.py` tạo ego theo `action_type.vehicle_class`. Với `DiscreteMetaAction`,
lớp đó tạo ra `MDPVehicle`. Sau mỗi lần `reset`, script gọi `IDMVehicle.create_from` để giữ
trạng thái xuất phát, thay xe cũ trong `env.road.vehicles` và gán xe mới vào `env.vehicle`.
Setter trong `envs/common/abstract.py` cập nhật danh sách xe do môi trường điều khiển.

Script truyền mã `IDLE` hợp lệ vào `step`. `Road.act()` gọi `act()` của từng xe ở mỗi
bước vật lý. Theo `vehicle/behavior.py`, `IDMVehicle.act()` tự tính gia tốc theo IDM và
dùng MOBIL để quyết định đổi làn. Sau mỗi bước, script đọc `env.unwrapped.vehicle.position`,
`heading`, `speed` và `lane_index`. Chỉ số làn gồm nút đầu, nút cuối và số thứ tự làn.

Seed 1 được chọn để quan sát thao tác đổi làn trong 20 bước. Chỉ số làn đổi lần đầu ở bước
6, tại 1,2 giây. Cờ `terminated` và `truncated` đều là `False` trong lượt chạy này.

## Đầu ra của script

```text
gymnasium==1.4.0
highway-env==1.12.2
torch==2.10.0+cpu
Torch CUDA version: None
Registered environment IDs (32):
['exit-v0',
 'exit-v1',
 'highway-fast-v0',
 'highway-v0',
 'intersection-multi-agent-v0',
 'intersection-multi-agent-v1',
 'intersection-multi-agent-v2',
 'intersection-v0',
 'intersection-v1',
 'intersection-v2',
 'lane-keeping-v0',
 'merge-generic-v0',
 'merge-generic-v1',
 'merge-v0',
 'merge-v1',
 'parking-ActionRepeat-v0',
 'parking-parked-v0',
 'parking-v0',
 'racetrack-large-v0',
 'racetrack-large-v1',
 'racetrack-oval-v0',
 'racetrack-oval-v1',
 'racetrack-v0',
 'racetrack-v1',
 'random-road-v0',
 'roundabout-generic-v0',
 'roundabout-generic-v1',
 'roundabout-v0',
 'roundabout-v1',
 'two-way-v0',
 'u-turn-v0',
 'u-turn-v1']
Default config for highway-v0:
{'action': {'type': 'DiscreteMetaAction'},
 'centering_position': [0.3, 0.5],
 'collision_reward': -1,
 'controlled_vehicles': 1,
 'duration': 40,
 'ego_spacing': 2,
 'high_speed_reward': 0.4,
 'initial_lane_id': None,
 'lane_change_reward': 0,
 'lanes_count': 4,
 'manual_control': False,
 'neighbour_vehicles_connected_lanes': False,
 'normalize_reward': True,
 'observation': {'type': 'Kinematics'},
 'offroad_terminal': False,
 'offscreen_rendering': None,
 'other_vehicles_type': 'highway_env.vehicle.behavior.IDMVehicle',
 'policy_frequency': 1,
 'real_time_rendering': False,
 'render_agent': True,
 'reward_speed_range': [20, 30],
 'right_lane_reward': 0.1,
 'scaling': 5.5,
 'screen_height': 150,
 'screen_width': 600,
 'show_trajectories': False,
 'simulation_frequency': 15,
 'vehicles_count': 50,
 'vehicles_density': 1}
Base observation space: Box(-inf, inf, (5, 5), float32)
Reset observation shape: (5, 5)
Kinematics features: ['presence', 'x', 'y', 'vx', 'vy']
Action types and example spaces:
  ContinuousAction: Box(-1.0, 1.0, (2,), float32)
  DiscreteAction: Discrete(9)
  DiscreteMetaAction: Discrete(5)
  MultiAgentAction: Tuple(Discrete(5))
Base meta-actions: {0: 'LANE_LEFT', 1: 'IDLE', 2: 'LANE_RIGHT', 3: 'FASTER', 4: 'SLOWER'}
Available at reset: [1, 0, 2, 3, 4]
Default frequencies: 15 Hz simulation, 1 Hz policy
Base frequencies: 15 Hz simulation, 5 Hz policy
Base time steps: physics=0.06666667 s, frames=0.2 s
Original ego: MDPVehicle
Expert ego: IDMVehicle, MOBIL enabled=True, initial lane_index=('0', '1', 1)
Expert rollout: seed=1, action=1 (IDLE)
step=01 t=0.20s position=(188.542, 4.000)m heading=0.0000rad speed=24.492m/s lane_index=('0', '1', 1) terminated=False truncated=False
step=02 t=0.40s position=(193.409, 4.000)m heading=0.0000rad speed=24.031m/s lane_index=('0', '1', 1) terminated=False truncated=False
step=03 t=0.60s position=(198.187, 4.000)m heading=0.0000rad speed=23.611m/s lane_index=('0', '1', 1) terminated=False truncated=False
step=04 t=0.80s position=(202.864, 3.759)m heading=-0.0965rad speed=23.226m/s lane_index=('0', '1', 1) terminated=False truncated=False
step=05 t=1.00s position=(207.390, 2.825)m heading=-0.2019rad speed=22.872m/s lane_index=('0', '1', 1) terminated=False truncated=False
step=06 t=1.20s position=(211.857, 1.954)m heading=-0.1865rad speed=22.544m/s lane_index=('0', '1', 0) terminated=False truncated=False
step=07 t=1.40s position=(216.296, 1.294)m heading=-0.1421rad speed=22.242m/s lane_index=('0', '1', 0) terminated=False truncated=False
step=08 t=1.60s position=(220.702, 0.837)m heading=-0.0997rad speed=21.962m/s lane_index=('0', '1', 0) terminated=False truncated=False
step=09 t=1.80s position=(225.066, 0.533)m heading=-0.0670rad speed=21.703m/s lane_index=('0', '1', 0) terminated=False truncated=False
step=10 t=2.00s position=(229.333, 1.224)m heading=0.1561rad speed=21.463m/s lane_index=('0', '1', 0) terminated=False truncated=False
step=11 t=2.20s position=(233.537, 2.016)m heading=0.1807rad speed=21.238m/s lane_index=('0', '1', 1) terminated=False truncated=False
step=12 t=2.40s position=(237.721, 2.658)m heading=0.1479rad speed=21.034m/s lane_index=('0', '1', 1) terminated=False truncated=False
step=13 t=2.60s position=(241.890, 3.118)m heading=0.1074rad speed=20.856m/s lane_index=('0', '1', 1) terminated=False truncated=False
step=14 t=2.80s position=(246.039, 3.430)m heading=0.0735rad speed=20.702m/s lane_index=('0', '1', 1) terminated=False truncated=False
step=15 t=3.00s position=(250.129, 3.050)m heading=-0.1253rad speed=20.566m/s lane_index=('0', '1', 1) terminated=False truncated=False
step=16 t=3.20s position=(254.151, 2.231)m heading=-0.1930rad speed=20.432m/s lane_index=('0', '1', 1) terminated=False truncated=False
step=17 t=3.40s position=(258.175, 1.530)m heading=-0.1679rad speed=20.529m/s lane_index=('0', '1', 0) terminated=False truncated=False
step=18 t=3.60s position=(262.261, 1.011)m heading=-0.1237rad speed=20.725m/s lane_index=('0', '1', 0) terminated=False truncated=False
step=19 t=3.80s position=(266.403, 0.653)m heading=-0.0845rad speed=20.907m/s lane_index=('0', '1', 0) terminated=False truncated=False
step=20 t=4.00s position=(270.589, 0.415)m heading=-0.0555rad speed=21.075m/s lane_index=('0', '1', 0) terminated=False truncated=False
```

## Câu hỏi phỏng vấn

- **Với K=5 và N=10, cửa sổ dữ liệu dài bao lâu?** Nếu khung thứ năm là hiện tại thì khung
  đầu tiên cách hiện tại 0,8 giây. Điểm dự đoán thứ mười cách hiện tại 2 giây.
- **Vì sao cần lưu cờ `dirty` cùng mã commit?** Mã commit định danh phiên bản đã lưu trong Git.
  Cờ `dirty` cho biết thư mục làm việc có thay đổi chưa được ghi vào commit tại thời điểm lưu cấu hình.
