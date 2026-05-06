import cv2
import numpy as np
import matplotlib.pyplot as plt
import time

def main():
    start = time.time()
    img_color = cv2.cvtColor(cv2.imread("images/sample7.jpg"), cv2.COLOR_BGR2RGB)
    img = cv2.cvtColor(img_color, cv2.COLOR_RGB2GRAY)
    img_canny = cv2.Canny(img, 50, 150)
    height, width = img.shape[:2]

    sobelx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    gradient_angles = np.rad2deg(np.arctan2(sobely, sobelx)) % 360

    threshold  = 20
    min_a      = 20
    max_a      = 80
    min_b      = 10
    max_b      = 80
    a_step     = 4
    b_step     = 4
    rot_step   = 10
    angle_step = 5
    angle_tolerance = 15

    a_values  = np.arange(min_a, max_a, a_step)
    b_values  = np.arange(min_b, max_b, b_step)
    rot_angles = np.arange(0, 180, rot_step)

    n_a    = len(a_values)
    n_b    = len(b_values)
    n_rots = len(rot_angles)

    mem_bytes = height * width * n_a * n_b * n_rots * 4
    print(f"Accumulator size: {mem_bytes / 1e6:.1f} MB")

    accumulator = np.zeros((height, width, n_a, n_b, n_rots), dtype=np.int32)

    all_theta_deg = np.arange(0, 360, angle_step)
    cos_table = np.cos(np.deg2rad(all_theta_deg))
    sin_table = np.sin(np.deg2rad(all_theta_deg))

    cos_rots = np.cos(np.deg2rad(rot_angles))
    sin_rots = np.sin(np.deg2rad(rot_angles))

    edge_pos = np.argwhere(img_canny > 0)

    for y, x in edge_pos:
        center_angle = gradient_angles[y, x]
        lo = (center_angle - angle_tolerance) % 360
        hi = (center_angle + angle_tolerance) % 360

        if lo < hi:
            angle_mask = (all_theta_deg >= lo) & (all_theta_deg <= hi)
        else:
            angle_mask = (all_theta_deg >= lo) | (all_theta_deg <= hi)

        cos_vals = cos_table[angle_mask]
        sin_vals = sin_table[angle_mask]

        for rot_idx, (cos_r, sin_r) in enumerate(zip(cos_rots, sin_rots)):
            for a_idx, a in enumerate(a_values):
                for b_idx, b in enumerate(b_values):
                    if b > a:
                        continue
                    cx = (x - (a * cos_vals * cos_r - b * sin_vals * sin_r)).astype(int)
                    cy = (y - (a * cos_vals * sin_r + b * sin_vals * cos_r)).astype(int)

                    valid = (cx >= 0) & (cx < width) & (cy >= 0) & (cy < height)
                    np.add.at(accumulator, (cy[valid], cx[valid], a_idx, b_idx, rot_idx), 1)

    peaks = np.argwhere(accumulator > threshold)
    print(f"Accumulator max votes: {accumulator.max()}")
    print(f"Peaks found: {len(peaks)}")

    ellipses = []
    for cy, cx, a_idx, b_idx, rot_idx in peaks:
        a   = a_values[a_idx]
        b   = b_values[b_idx]
        rot = rot_angles[rot_idx]
        ellipses.append((cx, cy, a, b, rot))

    for x, y, a, b, rot in ellipses:
        cv2.ellipse(
            img_color,
            center=(x, y),
            axes=(a, b),
            angle=rot,
            startAngle=0,
            endAngle=360,
            color=(255, 0, 0),
            thickness=1
        )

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