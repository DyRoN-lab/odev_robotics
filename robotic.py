import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import math
import random

class AircraftFuselageEnv:
    def __init__(self):
        # 2B Ortam Sınırları (Uçak gövdesi 35m x 24m)
        self.x_min, self.x_max = 0.0, 35.0
        self.y_min, self.y_max = 0.0, 24.0
        
        # Başlangıç ve Hedef 
        self.start_pos = (2.0, 2.0)
        self.goal_pos = (32.0, 5.0)
        
        # Engeller Sözlüğü - Farklı şekiller (rect, circle, triangle)
        self.obstacles = [
            # --- 1-2: BAŞLANGIÇ HUNİSİ ---
            {'type': 'rect', 'x': 8.0, 'y': 0.0, 'w': 2.0, 'h': 3.0},
            {'type': 'rect', 'x': 8.0, 'y': 9.0, 'w': 2.0, 'h': 15.0},
            
            # --- 3-4: BÖLÜNMÜŞ U-TUZAK ÜST KOLU (Üst kısım üçgen yapıldı) ---
            {'type': 'rect', 'x': 14.0, 'y': 8.0, 'w': 5.0, 'h': 6.0},  # Alt parça (dikdörtgen)
            # Üst parça (Tavana doğru daralan bir üçgen)
            {'type': 'triangle', 'vertices': [(14.0, 16.0), (19.0, 16.0), (14.0, 24.0)]}, 
            
            # --- 5-6: U'NUN DİĞER PARÇALARI ---
            {'type': 'rect', 'x': 18.0, 'y': 3.0, 'w': 1.5, 'h': 5.0},
            {'type': 'rect', 'x': 14.0, 'y': 3.0, 'w': 5.0, 'h': 1.0},
            
            # --- 7: KAÇIŞ ZORLUĞU ---
            {'type': 'rect', 'x': 21.0, 'y': 0.0, 'w': 2.0, 'h': 2.5},
            
            # --- 8-9: BÖLÜNMÜŞ SAĞ ÜST BLOK (Araya geçit eklendi) ---
            {'type': 'rect', 'x': 22.0, 'y': 8.0, 'w': 2.0, 'h': 7.0},  
            {'type': 'rect', 'x': 22.0, 'y': 17.0, 'w': 2.0, 'h': 7.0}, 
            
            # --- 10-11: HEDEFE GİDEN SON GEÇİT ---
            {'type': 'rect', 'x': 26.0, 'y': 7.0, 'w': 1.5, 'h': 4.5},
            {'type': 'rect', 'x': 26.0, 'y': 1.0, 'w': 1.5, 'h': 2.0},
            
            # --- YENİ ŞEKİLLER: DAİRELER ---
            {'type': 'circle', 'x': 10.7, 'y': 16.7, 'r': 1.5}, 
            {'type': 'circle', 'x': 29.0, 'y': 1.5, 'r': 1.5},   
            
            # --- YENİ ŞEKİLLER: ÜÇGENLER ---
            {'type': 'triangle', 'vertices': [(4.0, 12.0), (7.0, 12.0), (5.5, 14.5)]}, 
            {'type': 'triangle', 'vertices': [(13.0, 1.5), (15.0, 0.0), (11.0, 0.0)]}, 
            
            # Kalan dekoratif kareler
            {'type': 'rect', 'x': 29.0, 'y': 13.0, 'w': 2.0, 'h': 3.0},
            {'type': 'rect', 'x': 30.0, 'y': 10.5, 'w': 1.5, 'h': 1.5}
        ]

    def draw_env(self, ax):
        """Ortamı, engelleri, başlangıç ve hedef noktalarını çizer."""
        ax.set_xlim(self.x_min, self.x_max)
        ax.set_ylim(self.y_min, self.y_max)
        ax.set_aspect('equal')
        
        # Geometrilere göre Engelleri Çiz
        for obs in self.obstacles:
            if obs['type'] == 'rect':
                patch = patches.Rectangle((obs['x'], obs['y']), obs['w'], obs['h'], linewidth=1, edgecolor='black', facecolor='gray')
            elif obs['type'] == 'circle':
                patch = patches.Circle((obs['x'], obs['y']), obs['r'], linewidth=1, edgecolor='black', facecolor='gray')
            elif obs['type'] == 'triangle':
                patch = patches.Polygon(obs['vertices'], closed=True, linewidth=1, edgecolor='black', facecolor='gray')
            
            ax.add_patch(patch)
            
        # Başlangıç ve Hedef Noktalarını Çiz
        ax.plot(self.start_pos[0], self.start_pos[1], 'bx', markersize=11, label='Başlangıç')
        ax.plot(self.goal_pos[0], self.goal_pos[1], 'gx', markersize=11, label='Hedef')
        ax.grid(True, linestyle='--', alpha=0.6)


class Node:
    """RRT ağacındaki her bir dalı temsil eder."""
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.parent = None


class RRT_APF:
    def __init__(self, env):
        self.env = env
        self.start = Node(env.start_pos[0], env.start_pos[1])
        self.goal = Node(env.goal_pos[0], env.goal_pos[1])
        
        self.step_size = 0.5       
        self.max_iter = 15000       
        self.goal_sample_rate = 0.15 
        self.inflation_radius = 0.5 
        
        self.k_att = 1.0           
        self.k_rep = 1.0           
        self.rep_range = 1.2       
        
        self.weight_rand = 0.5     
        self.weight_apf = 0.7      

    def calc_dist_and_angle(self, from_node, to_node):
        dx = to_node.x - from_node.x
        dy = to_node.y - from_node.y
        d = math.hypot(dx, dy)
        theta = math.atan2(dy, dx)
        return d, theta

    def get_closest_point_on_obstacle(self, node, obs):
        """Bir noktanın (node) verilen engele olan en kısa mesafesini ve en yakın noktasını bulur."""
        nx, ny = node.x, node.y
        
        if obs['type'] == 'rect':
            cx = max(obs['x'], min(nx, obs['x'] + obs['w']))
            cy = max(obs['y'], min(ny, obs['y'] + obs['h']))
            dist = math.hypot(nx - cx, ny - cy)
            return cx, cy, dist
            
        elif obs['type'] == 'circle':
            cx, cy, r = obs['x'], obs['y'], obs['r']
            d_center = math.hypot(nx - cx, ny - cy)
            if d_center == 0:
                return cx, cy, 0
            px = cx + r * (nx - cx) / d_center
            py = cy + r * (ny - cy) / d_center
            dist = max(0.0, d_center - r)
            return px, py, dist
            
        elif obs['type'] == 'triangle':
            vertices = obs['vertices']
            min_dist = float('inf')
            closest_px, closest_py = nx, ny
            
            # Üçgenin 3 kenarına olan mesafeleri kontrol et
            for i in range(3):
                x1, y1 = vertices[i]
                x2, y2 = vertices[(i+1)%3]
                
                l2 = (x2 - x1)**2 + (y2 - y1)**2
                if l2 == 0:
                    d = math.hypot(nx - x1, ny - y1)
                    px, py = x1, y1
                else:
                    t = max(0, min(1, ((nx - x1)*(x2 - x1) + (ny - y1)*(y2 - y1)) / l2))
                    px = x1 + t * (x2 - x1)
                    py = y1 + t * (y2 - y1)
                    d = math.hypot(nx - px, ny - py)
                
                if d < min_dist:
                    min_dist = d
                    closest_px, closest_py = px, py
                    
            return closest_px, closest_py, min_dist

    def is_collision_free(self, node):
        """Düğümün herhangi bir engelin kalkanına girip girmediğini kontrol eder."""
        if not (self.env.x_min + self.inflation_radius <= node.x <= self.env.x_max - self.inflation_radius and \
                self.env.y_min + self.inflation_radius <= node.y <= self.env.y_max - self.inflation_radius):
            return False
            
        for obs in self.env.obstacles:
            _, _, dist = self.get_closest_point_on_obstacle(node, obs)
            if dist <= self.inflation_radius:
                return False
        return True

    def calculate_apf_vector(self, node):
        """Düğüm üzerindeki toplam APF (Çekici + İtici) vektörünü hesaplar."""
        dx_goal = self.goal.x - node.x
        dy_goal = self.goal.y - node.y
        dist_goal = math.hypot(dx_goal, dy_goal)
        
        F_x_att = self.k_att * (dx_goal / dist_goal) if dist_goal > 0 else 0
        F_y_att = self.k_att * (dy_goal / dist_goal) if dist_goal > 0 else 0
        
        F_x_rep, F_y_rep = 0.0, 0.0
        
        for obs in self.env.obstacles:
            closest_x, closest_y, dist_obs = self.get_closest_point_on_obstacle(node, obs)
            
            if 0 < dist_obs < self.rep_range:
                dx_obs = node.x - closest_x
                dy_obs = node.y - closest_y
                force_mag = self.k_rep * (1.0/dist_obs - 1.0/self.rep_range) * (1.0/(dist_obs**2))
                F_x_rep += force_mag * (dx_obs / dist_obs)
                F_y_rep += force_mag * (dy_obs / dist_obs)
                
        return (F_x_att + F_x_rep), (F_y_att + F_y_rep)

    def steer_with_apf(self, from_node, to_node):
        dx_rand = to_node.x - from_node.x
        dy_rand = to_node.y - from_node.y
        dist_rand = math.hypot(dx_rand, dy_rand)
        V_x_rand = dx_rand / dist_rand if dist_rand > 0 else 0
        V_y_rand = dy_rand / dist_rand if dist_rand > 0 else 0
        
        V_x_apf, V_y_apf = self.calculate_apf_vector(from_node)
        dist_apf = math.hypot(V_x_apf, V_y_apf)
        if dist_apf > 0:
            V_x_apf /= dist_apf
            V_y_apf /= dist_apf
            
        V_x_total = (self.weight_rand * V_x_rand) + (self.weight_apf * V_x_apf)
        V_y_total = (self.weight_rand * V_y_rand) + (self.weight_apf * V_y_apf)
        
        final_angle = math.atan2(V_y_total, V_x_total)
        new_node = Node(from_node.x + self.step_size * math.cos(final_angle),
                        from_node.y + self.step_size * math.sin(final_angle))
        new_node.parent = from_node
        return new_node

    def get_nearest_node(self, node_list, rand_node):
        dlist = [(node.x - rand_node.x)**2 + (node.y - rand_node.y)**2 for node in node_list]
        min_ind = dlist.index(min(dlist))
        return node_list[min_ind]

    def generate_final_course(self, goal_ind, node_list):
        path = [[self.goal.x, self.goal.y]]
        node = node_list[goal_ind]
        while node.parent is not None:
            path.append([node.x, node.y])
            node = node.parent
        path.append([self.start.x, self.start.y])
        return path

    def plan(self):
        node_list = [self.start]
        
        for i in range(self.max_iter):
            if random.random() > self.goal_sample_rate:
                rnd_node = Node(random.uniform(self.env.x_min, self.env.x_max),
                                random.uniform(self.env.y_min, self.env.y_max))
            else:
                rnd_node = Node(self.goal.x, self.goal.y)
                
            nearest_node = self.get_nearest_node(node_list, rnd_node)
            new_node = self.steer_with_apf(nearest_node, rnd_node)
            
            if self.is_collision_free(new_node):
                node_list.append(new_node)
                
                d, _ = self.calc_dist_and_angle(new_node, self.goal)
                if d <= self.step_size:
                    final_node = self.steer_with_apf(new_node, self.goal)
                    if self.is_collision_free(final_node):
                        node_list.append(final_node)
                        return self.generate_final_course(len(node_list) - 1, node_list), node_list
                        
        print("Hedefe ulaşılamadı! Maksimum iterasyon aşıldı.")
        return None, node_list

    def draw_graph(self, ax, path=None, node_list=None):
        self.env.draw_env(ax)
        
        if node_list is not None:
            for node in node_list:
                if node.parent:
                    ax.plot([node.x, node.parent.x], [node.y, node.parent.y], "-c", linewidth=0.5)
                    
        if path is not None:
            ax.plot([x for (x, y) in path], [y for (x, y) in path], '-r', linewidth=2.5, label='RRT-APF Ana Rota')
            ax.legend()


class DifferentialRobot:
    def __init__(self, start_pos, dt=0.1):
        # Gerçek Durum (Ground Truth)
        self.x = start_pos[0]
        self.y = start_pos[1]
        self.theta = 0.0
        
        # Dead Reckoning (Sadece Enkoder ile Tahmin)
        self.dr_x = start_pos[0]
        self.dr_y = start_pos[1]
        self.dr_theta = 0.0

        # Fiziksel Kısıtlamalar
        self.max_v = 1.0       # Maksimum doğrusal hız (m/s)
        self.max_w = np.pi/4   # Maksimum açısal hız (rad/s)
        self.dt = dt           # Zaman adımı
        
        # Hata/Gürültü Modelleri (Standart Sapmalar)
        self.v_noise_std = 0.05 # Doğrusal hız gürültüsü
        # HATA DÜZELTİLDİ: np.math.radians yerine math.radians kullanıldı
        self.w_noise_std = math.radians(3.0) # Açısal hız gürültüsü
        
    def move(self, v, w):
        """Robotu hareket ettirir ve sensör (enkoder) ölçümünü simüle eder."""
        # Kısıtlamaları uygula
        v = np.clip(v, 0, self.max_v)
        w = np.clip(w, -self.max_w, self.max_w)
        
        # 1. GERÇEK HAREKET (Ground Truth)
        self.x += v * np.cos(self.theta) * self.dt
        self.y += v * np.sin(self.theta) * self.dt
        self.theta += w * self.dt
        self.theta = math.atan2(np.sin(self.theta), np.cos(self.theta))
        
        # 2. ENKODER SİMÜLASYONU (Gürültülü Ölçüm)
        v_noisy = v + np.random.normal(0, self.v_noise_std)
        w_noisy = w + np.random.normal(0, self.w_noise_std)
        
        # Dead reckoning güncellemesi (Zamanla hata birikir)
        self.dr_x += v_noisy * np.cos(self.dr_theta) * self.dt
        self.dr_y += v_noisy * np.sin(self.dr_theta) * self.dt
        self.dr_theta += w_noisy * self.dt
        self.dr_theta = math.atan2(np.sin(self.dr_theta), np.cos(self.dr_theta))
        
        return v_noisy, w_noisy # EKF'ye beslenecek gürültülü kontrol komutları

# HATA DÜZELTİLDİ: np.math.radians yerine math.radians kullanıldı
class IMUSensor:
    def __init__(self, yaw_noise_std=math.radians(2.0)):
        self.yaw_noise_std = yaw_noise_std
        
    def get_measurement(self, true_theta):
        """Gerçek açıya gürültü ekleyerek IMU ölçümünü simüle eder."""
        noisy_theta = true_theta + np.random.normal(0, self.yaw_noise_std)
        # Açıyı [-pi, pi] aralığında tut
        return math.atan2(np.sin(noisy_theta), np.cos(noisy_theta))

class EKF:
    def __init__(self, start_pos, dt):
        self.dt = dt
        
        # Durum Vektörü [x, y, theta] (Tahmin edilen konum)
        self.mu = np.array([start_pos[0], start_pos[1], 0.0]).reshape(3, 1)
        
        # Kovaryans Matrisi (Belirsizlik)
        self.Sigma = np.eye(3) * 0.1 
        
        # Süreç Gürültüsü (Enkoder'e güvenmeme katsayısı)
        # HATA DÜZELTİLDİ
        self.R = np.diag([0.1, 0.1, math.radians(5.0)]) ** 2
        
        # Ölçüm Gürültüsü (IMU'ya güvenmeme katsayısı)
        # HATA DÜZELTİLDİ
        self.Q = np.array([[math.radians(2.0)**2]])
        
    def predict(self, u_noisy):
        """Enkoder (kontrol) verisi ile konumu tahmin et (Tahmin Adımı)."""
        v, w = u_noisy[0], u_noisy[1]
        theta = self.mu[2, 0]
        
        # Non-holonomik kinematik modele göre durum tahmini
        self.mu[0, 0] += v * np.cos(theta) * self.dt
        self.mu[1, 0] += v * np.sin(theta) * self.dt
        self.mu[2, 0] += w * self.dt
        self.mu[2, 0] = math.atan2(np.sin(self.mu[2, 0]), np.cos(self.mu[2, 0]))
        
        # Jacobian (G) - Sistemin o anki durumuna göre doğrusallaştırma
        G = np.array([
            [1.0, 0.0, -v * np.sin(theta) * self.dt],
            [0.0, 1.0,  v * np.cos(theta) * self.dt],
            [0.0, 0.0, 1.0]
        ])
        
        # Kovaryans tahmini
        self.Sigma = G @ self.Sigma @ G.T + self.R
        
    def update(self, z_imu):
        """IMU verisi ile tahmini düzelt (Güncelleme Adımı)."""
        # Sadece theta ölçüldüğü için gözlem matrisi (H)
        H = np.array([[0.0, 0.0, 1.0]])
        
        # Yenilik (Innovation) - Beklenen ile ölçülen arasındaki fark
        z_pred = H @ self.mu
        y = z_imu - z_pred[0, 0]
        y = math.atan2(np.sin(y), np.cos(y)) # Açı farkını düzelt
        
        # Yenilik Kovaryansı
        S = H @ self.Sigma @ H.T + self.Q
        
        # Kalman Kazancı (Kalman Gain)
        K = self.Sigma @ H.T @ np.linalg.inv(S)
        
        # Durumu ve Kovaryansı güncelle
        self.mu = self.mu + (K * y)
        self.mu[2, 0] = math.atan2(np.sin(self.mu[2, 0]), np.cos(self.mu[2, 0]))
        
        # (I - KH)Sigma hesaplamasının daha stabil versiyonu (Joseph form)
        I = np.eye(3)
        self.Sigma = (I - K @ H) @ self.Sigma
        
    def get_state(self):
        return self.mu.flatten()

class PurePursuitController:
    def __init__(self, path, lookahead_dist=1.0):
        self.path = path
        self.lookahead_dist = lookahead_dist
        self.target_idx = 0

    def get_control(self, state, max_v):
        """Robotun anlık durumuna göre doğrusal(v) ve açısal(w) hız komutlarını üretir."""
        rx, ry, rtheta = state[0], state[1], state[2]
        
        # En yakın hedef noktayı bul
        while self.target_idx < len(self.path) - 1:
            tx, ty = self.path[self.target_idx]
            dist = math.hypot(tx - rx, ty - ry)
            if dist < self.lookahead_dist:
                self.target_idx += 1
            else:
                break
                
        # Hedef noktaya yönel
        tx, ty = self.path[self.target_idx]
        alpha = math.atan2(ty - ry, tx - rx) - rtheta
        # Açıyı -pi ile pi arasına sıkıştır
        alpha = math.atan2(np.sin(alpha), np.cos(alpha))
        
        # Oransal kontrol (P-Controller)
        v = max_v if abs(alpha) < np.pi/4 else 0.1 # Hedefe bakmıyorsa yavaşla
        w = 2.0 * alpha # Açısal dönüşü ayarla
        
        # Hedefe varılıp varılmadığını kontrol et
        goal_dist = math.hypot(self.path[-1][0] - rx, self.path[-1][1] - ry)
        if goal_dist < 0.5:
            return 0.0, 0.0, True # Hedefe ulaşıldı
            
        return v, w, False

class LiDARSensor:
    def __init__(self, rrt_apf_instance, num_rays=36, max_range=4.0):
        self.rrt = rrt_apf_instance
        self.num_rays = num_rays
        self.max_range = max_range # Mesafe Sınırı (Algılama sınırı gereksinimi)
        self.step_size = 0.2

    def scan(self, robot_x, robot_y, robot_theta):
        """Robotun etrafına ışınlar göndererek engelleri tespit eder."""
        point_cloud = []
        angles = np.linspace(-np.pi, np.pi, self.num_rays) + robot_theta
        
        for angle in angles:
            for d in np.arange(0, self.max_range, self.step_size):
                ray_x = robot_x + d * math.cos(angle)
                ray_y = robot_y + d * math.sin(angle)
                
                # Geçici bir Node oluşturup ortamda çarpışma var mı kontrol ediyoruz
                test_node = Node(ray_x, ray_y)
                # Enflasyon olmadan gerçek engeli bulmak için
                original_inflation = self.rrt.inflation_radius
                self.rrt.inflation_radius = 0.0 
                is_free = self.rrt.is_collision_free(test_node)
                self.rrt.inflation_radius = original_inflation
                
                if not is_free:
                    point_cloud.append((ray_x, ray_y))
                    break # Engeli vurdu, bu ışını durdur
                    
        return point_cloud


# --- Dinamik Simülasyon Bloğu ---
if __name__ == "__main__":
    env = AircraftFuselageEnv()
    rrt_apf = RRT_APF(env)
    
    print("1. RRT-APF Algoritması küresel rotayı arıyor...")
    path, node_list = rrt_apf.plan()
    
    if path is None:
        print("Yol bulunamadı! Simülasyon başlatılamıyor.")
    else:
        path.reverse() # Start'tan Goal'e doğru sırala
        print("Rota bulundu! Dinamik simülasyon başlatılıyor...")
        
        # 2. Sistem Bileşenlerini Başlat
        dt = 0.1
        robot = DifferentialRobot(env.start_pos, dt)
        imu = IMUSensor()
        ekf = EKF(env.start_pos, dt)
        controller = PurePursuitController(path)
        lidar = LiDARSensor(rrt_apf)
        
        # Kayıt Listeleri (Grafikler için)
        true_trajectory = []
        dr_trajectory = []
        ekf_trajectory = []
        lidar_points_global = []
        
        fig, ax = plt.subplots(figsize=(14, 9))
        
        # 3. Ana Kontrol Döngüsü
        max_sim_steps = 1500
        for step in range(max_sim_steps):
            # A) Sensör Füzyonu Tahmini (EKF)
            estimated_state = ekf.get_state()
            
            # B) Kontrolcü ile Komut Üret (Tahmin edilen konuma göre)
            v_cmd, w_cmd, is_goal_reached = controller.get_control(estimated_state, robot.max_v)
            if is_goal_reached:
                print(f"Hedefe başarıyla ulaşıldı! (Adım: {step})")
                break
                
            # C) Robotu Fiziksel Olarak Hareket Ettir ve Enkoder verisi al
            v_noisy, w_noisy = robot.move(v_cmd, w_cmd)
            
            # D) IMU ve LiDAR Ölçümleri Al
            imu_yaw = imu.get_measurement(robot.theta)
            current_scan = lidar.scan(robot.x, robot.y, robot.theta)
            lidar_points_global.extend(current_scan)
            
            # E) Kalman Filtresini Güncelle (Füzyon)
            ekf.predict([v_noisy, w_noisy]) # Enkoder ile tahmin et
            ekf.update(imu_yaw)             # IMU ile düzelt
            
            # F) Verileri Kaydet
            true_trajectory.append((robot.x, robot.y))
            dr_trajectory.append((robot.dr_x, robot.dr_y))
            ekf_trajectory.append((estimated_state[0], estimated_state[1]))

        # --- GÖRSELLEŞTİRME ---
        env.draw_env(ax)
        
        # Referans RRT Rotası
        ax.plot([p[0] for p in path], [p[1] for p in path], '--', color='gray', linewidth=2, label='RRT Referans Rota')
        
        # Dead Reckoning (Sadece Enkoder - Sapmalı)
        ax.plot([p[0] for p in dr_trajectory], [p[1] for p in dr_trajectory], '-y', linewidth=2, label='Dead Reckoning (Hatalı)')
        
        # Gerçek Robot Yolu
        ax.plot([p[0] for p in true_trajectory], [p[1] for p in true_trajectory], '-b', linewidth=3, label='Gerçek Yol (Ground Truth)')
        
        # EKF Tahmini Yol (Sensör Füzyonu)
        ax.plot([p[0] for p in ekf_trajectory], [p[1] for p in ekf_trajectory], '-r', linewidth=2, linestyle=':', label='EKF Tahmini Yol')
        
        # LiDAR Noktaları
        if lidar_points_global:
            ax.scatter([p[0] for p in lidar_points_global], [p[1] for p in lidar_points_global], s=3, c='orange', alpha=0.3, label='LiDAR Tarama')
        
        plt.title("Sensör Füzyonu ve EKF ile Dinamik Navigasyon")
        plt.xlabel("X [m]")
        plt.ylabel("Y [m]")
        plt.legend(loc='upper right')        
        # plt.show()
        # --- (Mevcut kodunuzun görselleştirme kısmı burada bitiyordu) ---
        plt.title("Sensör Füzyonu ve EKF ile Dinamik Navigasyon")
        plt.xlabel("X [m]")
        plt.ylabel("Y [m]")
        plt.legend(loc='upper right')
        
        # --- YENİ EKLENEN KISIM: HATA ANALİZİ VE İKİNCİ GRAFİK ---
        
        # 1. Hataları (Distance Error) Hesapla
        dr_errors = []
        ekf_errors = []
        time_steps = range(len(true_trajectory))
        
        for i in time_steps:
            tx, ty = true_trajectory[i]
            
            # Dead Reckoning Hatası
            dr_x, dr_y = dr_trajectory[i]
            dr_err = math.hypot(tx - dr_x, ty - dr_y)
            dr_errors.append(dr_err)
            
            # EKF (Sensör Füzyonu) Hatası
            ekf_x, ekf_y = ekf_trajectory[i]
            ekf_err = math.hypot(tx - ekf_x, ty - ekf_y)
            ekf_errors.append(ekf_err)

        # 2. Genel RMSE Değerlerini Hesapla
        dr_rmse = np.sqrt(np.mean(np.array(dr_errors)**2))
        ekf_rmse = np.sqrt(np.mean(np.array(ekf_errors)**2))
        
        print(f"\n--- Hata Analizi Sonuçları ---")
        print(f"Dead Reckoning RMSE (Sadece Enkoder): {dr_rmse:.3f} m")
        print(f"EKF RMSE (Sensör Füzyonu): {ekf_rmse:.3f} m")
        print(f"İyileşme Oranı: % {((dr_rmse - ekf_rmse) / dr_rmse) * 100:.1f}")

        # 3. İkinci Figürü (Hata Grafiğini) Çiz
        fig2, ax2 = plt.subplots(figsize=(10, 5))
        
        ax2.plot(time_steps, dr_errors, '-y', linewidth=2, label=f'Dead Reckoning Hatası (RMSE={dr_rmse:.2f}m)')
        ax2.plot(time_steps, ekf_errors, '-r', linewidth=2, label=f'EKF Hatası (RMSE={ekf_rmse:.2f}m)')
        
        ax2.set_title("Zaman Boyunca Konum Hatası (Mesafe Farkı)")
        ax2.set_xlabel("Zaman Adımı")
        ax2.set_ylabel("Konum Hatası [m]")
        ax2.grid(True, linestyle='--', alpha=0.6)
        ax2.legend()

        # Her iki grafiği de göster (Harita ve Hata Grafiği)
        plt.show()

