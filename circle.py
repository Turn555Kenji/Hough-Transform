import cv2
import numpy as np
import matplotlib.pyplot as plt
import time

def main():
    start = time.time()

    img = cv2.imread("images/sample7.jpg", cv2.IMREAD_GRAYSCALE)
    img_color = cv2.cvtColor(cv2.imread("images/sample7.jpg"), cv2.COLOR_BGR2RGB)
    img_canny = cv2.Canny(img, 50, 150)
    height, width = img.shape[:2]

    sobelx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    gradient_angles = np.rad2deg(np.arctan2(sobely, sobelx)) % 360

    threshold = 80
    min_radius = 20
    max_radius = 80

    radius_step = 1
    angle_step = 1
    angle_tolerance = 10

    radii = np.arange(min_radius, max_radius, radius_step)
    n_radii = len(radii)

    all_theta_deg = np.arange(0, 360, angle_step)
    cos_table = np.cos(np.deg2rad(all_theta_deg))
    sin_table = np.sin(np.deg2rad(all_theta_deg))

    accumulator = np.zeros((height, width, n_radii), dtype=np.int32)

    edge_pos = np.argwhere(img_canny > 0)

    for y, x in edge_pos:
        center_angle = gradient_angles[y, x]
        lo = (center_angle - angle_tolerance) % 360
        hi = (center_angle + angle_tolerance) % 360

        if lo < hi:
            angle_mask = (all_theta_deg >= lo) & (all_theta_deg <= hi)
        else:  # 0°/360°
            angle_mask = (all_theta_deg >= lo) | (all_theta_deg <= hi)

        cos_vals = cos_table[angle_mask]
        sin_vals = sin_table[angle_mask]

        a_candidates = (x - np.outer(radii, cos_vals)).astype(int)
        b_candidates = (y - np.outer(radii, sin_vals)).astype(int)

        for r_idx in range(n_radii):
            a = a_candidates[r_idx]
            b = b_candidates[r_idx]
            valid = (a >= 0) & (a < width) & (b >= 0) & (b < height)
            np.add.at(accumulator, (b[valid], a[valid], r_idx), 1)

    peaks = np.argwhere(accumulator > threshold)
    print(f"Accumulator max votes: {accumulator.max()}")
    print(f"Peaks found: {len(peaks)}")

    circles = []
    for b, a, r_idx in peaks:
        r = radii[r_idx]
        circles.append((a, b, r))

    for x, y, r in circles:
        cv2.circle(img_color, (x, y), r, (0, 0, 255), 1)

        
    time.sleep(1)
    end = time.time()

    print(f"Total runtime of the program is {end - start} seconds")

    fig, ax = plt.subplots(3)
    ax[0].imshow(img, cmap='gray', vmin=0, vmax=255)
    ax[1].imshow(img_canny, cmap='gray', vmin=0, vmax=255)
    ax[2].imshow(img_color, vmin=0, vmax=255)
    
    cv2.imwrite("images/output1.png", img_canny)
    cv2.imwrite("images/output2.png", cv2.cvtColor(img_color, cv2.COLOR_RGB2BGR))

    plt.show()
        

if __name__ == "__main__":
    main()