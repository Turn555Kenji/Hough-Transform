import cv2
import numpy as np
import matplotlib.pyplot as plt

def main():
    img_color = cv2.cvtColor(cv2.imread("images/sample9.jpg"), cv2.COLOR_BGR2RGB)
    img = cv2.cvtColor(img_color, cv2.COLOR_RGB2GRAY)
    img_canny = cv2.Canny(img, 50, 150)
    height, width = img.shape[:2]

    sobelx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    gradient_angles = np.rad2deg(np.arctan2(sobely, sobelx)) % 360

    threshold       = 25
    theta_step      = 1    # degrees
    angle_tolerance = 15

    max_rho   = int(np.sqrt(height**2 + width**2))
    all_theta = np.arange(0, 180, theta_step)
    cos_table = np.cos(np.deg2rad(all_theta))
    sin_table = np.sin(np.deg2rad(all_theta))

    accumulator = np.zeros((2 * max_rho, len(all_theta)), dtype=np.int32)

    edge_pos = np.argwhere(img_canny > 0)

    for y, x in edge_pos:
        center_angle = gradient_angles[y, x]
        lo = (center_angle - angle_tolerance) % 360
        hi = (center_angle + angle_tolerance) % 360

        if lo < hi:
            angle_mask = (all_theta >= lo) & (all_theta <= hi)
        else:
            angle_mask = (all_theta >= lo) | (all_theta <= hi)

        cos_vals  = cos_table[angle_mask]
        sin_vals  = sin_table[angle_mask]
        theta_idx = np.where(angle_mask)[0]

        rhos     = (x * cos_vals + y * sin_vals).astype(int) + max_rho
        valid    = (rhos >= 0) & (rhos < 2 * max_rho)
        np.add.at(accumulator, (rhos[valid], theta_idx[valid]), 1)

    peaks = np.argwhere(accumulator > threshold)
    print(f"Accumulator max votes: {accumulator.max()}")
    print(f"Peaks found: {len(peaks)}")

    for rho_idx, theta_idx in peaks:
        rho   = rho_idx - max_rho
        theta = np.deg2rad(all_theta[theta_idx])

        cos_t = np.cos(theta)
        sin_t = np.sin(theta)

        x0 = cos_t * rho
        y0 = sin_t * rho

        x1 = int(x0 + 2000 * (-sin_t))
        y1 = int(y0 + 2000 * (cos_t))
        x2 = int(x0 - 2000 * (-sin_t))
        y2 = int(y0 - 2000 * (cos_t))

        cv2.line(img_color, (x1, y1), (x2, y2), (255, 0, 0), 1)

    fig, ax = plt.subplots(3)
    ax[0].imshow(img, cmap='gray', vmin=0, vmax=255)
    ax[1].imshow(img_canny, cmap='gray', vmin=0, vmax=255)
    ax[2].imshow(img_color)

    cv2.imwrite("images/output1.png", img_canny)
    cv2.imwrite("images/output2.png", cv2.cvtColor(img_color, cv2.COLOR_RGB2BGR))

    plt.show()

if __name__ == "__main__":
    main()