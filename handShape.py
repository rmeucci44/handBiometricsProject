import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import euclidean


#Image paths
image_paths = [
    "images/handWhite1.jpg",
    "images/handWhite2.jpg",
    "images/handWhite3.jpg",
    "images/handWhite4.jpg",
    "images/handWhite5.jpg"
]

#Load in the images
hand_images = []
for path in image_paths:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Error: Could not load image at {path}")
    else:
        hand_images.append(img)

#Stop if it can not load the image
if not hand_images:
    raise ValueError("No valid images were loaded. Check image paths!")

selected_points = []

#The manually selected points
def select_points(event, x, y, flags, param):
    global selected_points
    if event == cv2.EVENT_LBUTTONDOWN:
        selected_points.append((x, y))
        cv2.circle(param, (x, y), 3, (255, 0, 0), -1) 
        cv2.imshow("Select Points", param)

#Manually select the points of the axes
for i, img in enumerate(hand_images):
    selected_points = []
    clone = img.copy()
    cv2.imshow("Select Points", clone)
    cv2.setMouseCallback("Select Points", select_points, clone)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    if len(selected_points) % 2 != 0:
        raise ValueError(f"Image {i}: Ensure an even number of selected points!")

    np.save(f'points_hand_{i}.npy', np.array(selected_points))

#Perpendicular axes 
def compute_perpendicular_line(p1, p2, length=30):
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    norm = np.sqrt(dx**2 + dy**2) + 1e-6  #Avoid division by zero
    dx, dy = dx / norm, dy / norm
    perp_dx, perp_dy = -dy, dx  #Perpendicular direction
    mid_x, mid_y = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
    return (int(mid_x - perp_dx * length), int(mid_y - perp_dy * length)), \
           (int(mid_x + perp_dx * length), int(mid_y + perp_dy * length))

#Intensity profiles
def extract_intensity_profile(img, p1, p2, num_samples=20):
    line = np.linspace(p1, p2, num_samples, dtype=int)
    intensities = [img[y, x] for x, y in line if 0 <= x < img.shape[1] and 0 <= y < img.shape[0]]
    return intensities

#Feature vectors
feature_vectors = []
for i, img in enumerate(hand_images):
    points = np.load(f'points_hand_{i}.npy')
    feature_vector = []
    output_img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)  # Convert to BGR for colored overlays
    
    for j in range(0, len(points), 2):
        p1, p2 = points[j], points[j+1]

        # F1
        if j == 0:
            intensities = extract_intensity_profile(img, p1, p2)
            cv2.line(output_img, p1, p2, (255, 0, 0), 2)  #Made line blue
        else:
            #The perpendicular line
            perp_p1, perp_p2 = compute_perpendicular_line(p1, p2)
            intensities = extract_intensity_profile(img, perp_p1, perp_p2)
            cv2.line(output_img, p1, p2, (0, 255, 0), 2)  # Green lines for the main axes
            cv2.line(output_img, perp_p1, perp_p2, (0, 0, 255), 2)  #Red lines for perpendicular axes
        
        feature_vector.extend(intensities)
    
    feature_vectors.append(feature_vector)
    cv2.imwrite(f"annotated_hand_{i}.png", output_img)  # Save annotated image

#Calculate Euclidean Distances
num_images = len(feature_vectors)
distance_matrix = np.zeros((num_images, num_images))
for i in range(num_images):
    for j in range(i+1, num_images):
        dist = euclidean(feature_vectors[i], feature_vectors[j])
        distance_matrix[i, j] = dist
        distance_matrix[j, i] = dist  # Fill symmetric values

#Distance Matrix
plt.imshow(distance_matrix, cmap='hot', interpolation='nearest', vmin = 0, vmax = 2500)
plt.colorbar()
plt.title("Pairwise Euclidean Distance Matrix")
plt.show()

#Save the results
np.save("distance_matrix.npy", distance_matrix)
