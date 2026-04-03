import struct
import math
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable


def get_pointcloud(color_img, depth_img, camera_intrinsics):

    # Get depth image size
    im_h = depth_img.shape[0]
    im_w = depth_img.shape[1]

    # Project depth into 3D point cloud in camera coordinates
    pix_x,pix_y = np.meshgrid(np.linspace(0,im_w-1,im_w), np.linspace(0,im_h-1,im_h))
    cam_pts_x = np.multiply(pix_x-camera_intrinsics[0][2],depth_img/camera_intrinsics[0][0])
    cam_pts_y = np.multiply(pix_y-camera_intrinsics[1][2],depth_img/camera_intrinsics[1][1])
    cam_pts_z = depth_img.copy()
    cam_pts_x.shape = (im_h*im_w,1)
    cam_pts_y.shape = (im_h*im_w,1)
    cam_pts_z.shape = (im_h*im_w,1)

    # Reshape image into colors for 3D point cloud
    rgb_pts_r = color_img[:,:,0]
    rgb_pts_g = color_img[:,:,1]
    rgb_pts_b = color_img[:,:,2]
    rgb_pts_r.shape = (im_h*im_w,1)
    rgb_pts_g.shape = (im_h*im_w,1)
    rgb_pts_b.shape = (im_h*im_w,1)

    cam_pts = np.concatenate((cam_pts_x, cam_pts_y, cam_pts_z), axis=1)
    rgb_pts = np.concatenate((rgb_pts_r, rgb_pts_g, rgb_pts_b), axis=1)

    return cam_pts, rgb_pts


def get_heightmap(color_img, depth_img, cam_intrinsics, cam_pose, workspace_limits, heightmap_resolution):

    # Compute heightmap size
    heightmap_size = np.round(((workspace_limits[1][1] - workspace_limits[1][0])/heightmap_resolution, (workspace_limits[0][1] - workspace_limits[0][0])/heightmap_resolution)).astype(int)

    # Get 3D point cloud from RGB-D images
    surface_pts, color_pts = get_pointcloud(color_img, depth_img, cam_intrinsics)

    # Transform 3D point cloud from camera coordinates to robot coordinates
    surface_pts = np.transpose(np.dot(cam_pose[0:3,0:3],np.transpose(surface_pts)) + np.tile(cam_pose[0:3,3:],(1,surface_pts.shape[0])))

    # Sort surface points by z value
    sort_z_ind = np.argsort(surface_pts[:,2])
    surface_pts = surface_pts[sort_z_ind]
    color_pts = color_pts[sort_z_ind]

    # Filter out surface points outside heightmap boundaries
    heightmap_valid_ind = np.logical_and(np.logical_and(np.logical_and(np.logical_and(surface_pts[:,0] >= workspace_limits[0][0], surface_pts[:,0] < workspace_limits[0][1]), surface_pts[:,1] >= workspace_limits[1][0]), surface_pts[:,1] < workspace_limits[1][1]), surface_pts[:,2] < workspace_limits[2][1])
    surface_pts = surface_pts[heightmap_valid_ind]
    color_pts = color_pts[heightmap_valid_ind]

    # Create orthographic top-down-view RGB-D heightmaps
    color_heightmap_r = np.zeros((heightmap_size[0], heightmap_size[1], 1), dtype=np.uint8)
    color_heightmap_g = np.zeros((heightmap_size[0], heightmap_size[1], 1), dtype=np.uint8)
    color_heightmap_b = np.zeros((heightmap_size[0], heightmap_size[1], 1), dtype=np.uint8)
    depth_heightmap = np.zeros(heightmap_size)
    heightmap_pix_x = np.floor((surface_pts[:,0] - workspace_limits[0][0])/heightmap_resolution).astype(int)
    heightmap_pix_y = np.floor((surface_pts[:,1] - workspace_limits[1][0])/heightmap_resolution).astype(int)
    color_heightmap_r[heightmap_pix_y,heightmap_pix_x] = color_pts[:,[0]]
    color_heightmap_g[heightmap_pix_y,heightmap_pix_x] = color_pts[:,[1]]
    color_heightmap_b[heightmap_pix_y,heightmap_pix_x] = color_pts[:,[2]]
    color_heightmap = np.concatenate((color_heightmap_r, color_heightmap_g, color_heightmap_b), axis=2)
    depth_heightmap[heightmap_pix_y,heightmap_pix_x] = surface_pts[:,2]
    z_bottom = workspace_limits[2][0]
    depth_heightmap = depth_heightmap - z_bottom
    depth_heightmap[depth_heightmap < 0] = 0
    depth_heightmap[depth_heightmap == -z_bottom] = np.nan

    return color_heightmap, depth_heightmap

# Save a 3D point cloud to a binary .ply file
def pcwrite(xyz_pts, filename, rgb_pts=None):
    assert xyz_pts.shape[1] == 3, 'input XYZ points should be an Nx3 matrix'
    if rgb_pts is None:
        rgb_pts = np.ones(xyz_pts.shape).astype(np.uint8)*255
    assert xyz_pts.shape == rgb_pts.shape, 'input RGB colors should be Nx3 matrix and same size as input XYZ points'

    # Write header for .ply file
    pc_file = open(filename, 'wb')
    pc_file.write(bytearray('ply\n', 'utf8'))
    pc_file.write(bytearray('format binary_little_endian 1.0\n', 'utf8'))
    pc_file.write(bytearray(('element vertex %d\n' % xyz_pts.shape[0]), 'utf8'))
    pc_file.write(bytearray('property float x\n', 'utf8'))
    pc_file.write(bytearray('property float y\n', 'utf8'))
    pc_file.write(bytearray('property float z\n', 'utf8'))
    pc_file.write(bytearray('property uchar red\n', 'utf8'))
    pc_file.write(bytearray('property uchar green\n', 'utf8'))
    pc_file.write(bytearray('property uchar blue\n', 'utf8'))
    pc_file.write(bytearray('end_header\n', 'utf8'))

    # Write 3D points to .ply file
    for i in range(xyz_pts.shape[0]):
        pc_file.write(bytearray(struct.pack("fffccc",xyz_pts[i][0],xyz_pts[i][1],xyz_pts[i][2],rgb_pts[i][0].tostring(),rgb_pts[i][1].tostring(),rgb_pts[i][2].tostring())))
    pc_file.close()


def get_affordance_vis(grasp_affordances, input_images, num_rotations, best_pix_ind):
    vis = None
    for vis_row in range(num_rotations/4):
        tmp_row_vis = None
        for vis_col in range(4):
            rotate_idx = vis_row*4+vis_col
            affordance_vis = grasp_affordances[rotate_idx,:,:]
            affordance_vis[affordance_vis < 0] = 0 # assume probability
            # affordance_vis = np.divide(affordance_vis, np.max(affordance_vis))
            affordance_vis[affordance_vis > 1] = 1 # assume probability
            affordance_vis.shape = (grasp_affordances.shape[1], grasp_affordances.shape[2])
            affordance_vis = cv2.applyColorMap((affordance_vis*255).astype(np.uint8), cv2.COLORMAP_JET)
            input_image_vis = (input_images[rotate_idx,:,:,:]*255).astype(np.uint8)
            input_image_vis = cv2.resize(input_image_vis, (0,0), fx=0.5, fy=0.5, interpolation=cv2.INTER_NEAREST)
            affordance_vis = (0.5*cv2.cvtColor(input_image_vis, cv2.COLOR_RGB2BGR) + 0.5*affordance_vis).astype(np.uint8)
            if rotate_idx == best_pix_ind[0]:
                affordance_vis = cv2.circle(affordance_vis, (int(best_pix_ind[2]), int(best_pix_ind[1])), 7, (0,0,255), 2)
            if tmp_row_vis is None:
                tmp_row_vis = affordance_vis
            else:
                tmp_row_vis = np.concatenate((tmp_row_vis,affordance_vis), axis=1)
        if vis is None:
            vis = tmp_row_vis
        else:
            vis = np.concatenate((vis,tmp_row_vis), axis=0)

    return vis


def get_difference(color_heightmap, color_space, bg_color_heightmap):

    color_space = np.concatenate((color_space, np.asarray([[0.0, 0.0, 0.0]])), axis=0)
    color_space.shape = (color_space.shape[0], 1, 1, color_space.shape[1])
    color_space = np.tile(color_space, (1, color_heightmap.shape[0], color_heightmap.shape[1], 1))

    # Normalize color heightmaps
    color_heightmap = color_heightmap.astype(float)/255.0
    color_heightmap.shape = (1, color_heightmap.shape[0], color_heightmap.shape[1], color_heightmap.shape[2])
    color_heightmap = np.tile(color_heightmap, (color_space.shape[0], 1, 1, 1))

    bg_color_heightmap = bg_color_heightmap.astype(float)/255.0
    bg_color_heightmap.shape = (1, bg_color_heightmap.shape[0], bg_color_heightmap.shape[1], bg_color_heightmap.shape[2])
    bg_color_heightmap = np.tile(bg_color_heightmap, (color_space.shape[0], 1, 1, 1))

    # Compute nearest neighbor distances to key colors
    key_color_dist = np.sqrt(np.sum(np.power(color_heightmap - color_space,2), axis=3))
    # key_color_dist_prob = F.softmax(Variable(torch.from_numpy(key_color_dist), volatile=True), dim=0).data.numpy()

    bg_key_color_dist = np.sqrt(np.sum(np.power(bg_color_heightmap - color_space,2), axis=3))
    # bg_key_color_dist_prob = F.softmax(Variable(torch.from_numpy(bg_key_color_dist), volatile=True), dim=0).data.numpy()

    key_color_match = np.argmin(key_color_dist, axis=0)
    bg_key_color_match = np.argmin(bg_key_color_dist, axis=0)
    key_color_match[key_color_match == color_space.shape[0] - 1] = color_space.shape[0] + 1
    bg_key_color_match[bg_key_color_match == color_space.shape[0] - 1] = color_space.shape[0] + 2

    return np.sum(key_color_match == bg_key_color_match).astype(float)/np.sum(bg_key_color_match < color_space.shape[0]).astype(float)


def _filter_small_components(binary_mask, min_component_area):

    if np.sum(binary_mask) == 0:
        return binary_mask.astype(np.uint8), np.zeros((0, 2), dtype=np.float32)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask.astype(np.uint8), connectivity=8)
    filtered_mask = np.zeros_like(binary_mask, dtype=np.uint8)
    filtered_centroids = []

    for label_idx in range(1, num_labels):
        component_area = stats[label_idx, cv2.CC_STAT_AREA]
        if component_area >= min_component_area:
            filtered_mask[labels == label_idx] = 1
            filtered_centroids.append(centroids[label_idx])

    if len(filtered_centroids) == 0:
        return filtered_mask, np.zeros((0, 2), dtype=np.float32)

    return filtered_mask, np.asarray(filtered_centroids, dtype=np.float32)


def _normalize_positive_gain(value, scale):

    if scale <= 0:
        return 0.0
    return float(np.clip(value / scale, 0.0, 1.0))


def _get_edge_occupancy_ratio(occupancy_mask, edge_margin_pixels):

    if np.sum(occupancy_mask) == 0:
        return 0.0

    edge_margin_pixels = max(int(edge_margin_pixels), 1)
    edge_mask = np.zeros_like(occupancy_mask, dtype=np.uint8)
    edge_mask[:edge_margin_pixels, :] = 1
    edge_mask[-edge_margin_pixels:, :] = 1
    edge_mask[:, :edge_margin_pixels] = 1
    edge_mask[:, -edge_margin_pixels:] = 1

    edge_occupancy = np.logical_and(occupancy_mask > 0, edge_mask > 0)
    return float(np.sum(edge_occupancy)) / float(np.sum(occupancy_mask))


def _get_push_action_roi(best_pix_ind, heightmap_shape, push_length_pixels, push_width_pixels, roi_margin_pixels):

    roi_mask = np.zeros(heightmap_shape, dtype=np.uint8)
    if best_pix_ind is None:
        return roi_mask

    height, width = heightmap_shape
    rotate_idx = int(best_pix_ind[0])
    center_y = int(best_pix_ind[1])
    center_x = int(best_pix_ind[2])

    if center_y < 0 or center_y >= height or center_x < 0 or center_x >= width:
        return roi_mask

    rotate_theta = np.radians(rotate_idx * (360.0 / 16.0))
    direction_x = np.cos(rotate_theta)
    direction_y = np.sin(rotate_theta)
    end_x = int(np.clip(np.round(center_x + direction_x * push_length_pixels), 0, width - 1))
    end_y = int(np.clip(np.round(center_y + direction_y * push_length_pixels), 0, height - 1))

    line_thickness = max(int(push_width_pixels), 1)
    cv2.line(roi_mask, (center_x, center_y), (end_x, end_y), 1, thickness=line_thickness)

    if roi_margin_pixels > 0:
        kernel_size = max(int(roi_margin_pixels) * 2 + 1, 1)
        dilate_kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
        roi_mask = cv2.dilate(roi_mask, dilate_kernel, iterations=1)

    return roi_mask.astype(np.uint8)


def get_scene_push_metrics(depth_heightmap, heightmap_resolution, depth_threshold=0.01,
                           min_component_area=50, clearance_margin=0.04):

    depth_heightmap = np.nan_to_num(depth_heightmap.copy(), nan=0.0)
    occupancy_mask = (depth_heightmap > depth_threshold).astype(np.uint8)
    occupancy_mask, centroids = _filter_small_components(occupancy_mask, min_component_area)

    metrics = {
        'num_components': int(centroids.shape[0]),
        'separation': 0.0,
        'clearance': 0.0,
        'occupied_area': int(np.sum(occupancy_mask)),
    }

    if metrics['occupied_area'] == 0:
        return metrics

    ys, xs = np.where(occupancy_mask > 0)
    clearance_pixels = max(int(round(clearance_margin / heightmap_resolution)), 1)
    y0 = max(int(np.min(ys)) - clearance_pixels, 0)
    y1 = min(int(np.max(ys)) + clearance_pixels + 1, occupancy_mask.shape[0])
    x0 = max(int(np.min(xs)) - clearance_pixels, 0)
    x1 = min(int(np.max(xs)) + clearance_pixels + 1, occupancy_mask.shape[1])

    roi_occupancy = occupancy_mask[y0:y1, x0:x1]
    free_space_mask = ((1 - roi_occupancy) * 255).astype(np.uint8)
    free_space_distance = cv2.distanceTransform(free_space_mask, cv2.DIST_L2, 5)
    metrics['clearance'] = float(np.mean(free_space_distance >= clearance_pixels))

    if metrics['num_components'] >= 2:
        nearest_neighbor_distances = []
        for centroid_idx in range(metrics['num_components']):
            centroid_distances = np.linalg.norm(centroids - centroids[centroid_idx], axis=1)
            centroid_distances[centroid_idx] = np.inf
            nearest_neighbor_distances.append(np.min(centroid_distances))
        roi_diagonal = max(np.hypot(float(y1 - y0), float(x1 - x0)), 1.0)
        metrics['separation'] = float(np.mean(nearest_neighbor_distances) / roi_diagonal)

    return metrics


def get_push_helpfulness(prev_depth_heightmap, next_depth_heightmap, heightmap_resolution,
                         depth_threshold=0.01, min_component_area=50, clearance_margin=0.04,
                         prev_grasp_predictions=None, next_grasp_predictions=None,
                         best_pix_ind=None, push_length=0.1, push_width=0.03,
                         roi_margin=0.02, edge_margin=0.03):

    prev_metrics = get_scene_push_metrics(prev_depth_heightmap, heightmap_resolution,
                                          depth_threshold, min_component_area, clearance_margin)
    next_metrics = get_scene_push_metrics(next_depth_heightmap, heightmap_resolution,
                                          depth_threshold, min_component_area, clearance_margin)

    separation_gain = max(next_metrics['separation'] - prev_metrics['separation'], 0.0)
    clearance_gain = max(next_metrics['clearance'] - prev_metrics['clearance'], 0.0)
    component_gain = 0.0
    if next_metrics['num_components'] > prev_metrics['num_components']:
        component_gain = float(next_metrics['num_components'] - prev_metrics['num_components']) / max(prev_metrics['num_components'], 1)

    separation_loss = max(prev_metrics['separation'] - next_metrics['separation'], 0.0)
    clearance_loss = max(prev_metrics['clearance'] - next_metrics['clearance'], 0.0)

    prev_occupancy_mask = (np.nan_to_num(prev_depth_heightmap.copy(), nan=0.0) > depth_threshold).astype(np.uint8)
    next_occupancy_mask = (np.nan_to_num(next_depth_heightmap.copy(), nan=0.0) > depth_threshold).astype(np.uint8)
    edge_margin_pixels = max(int(round(edge_margin / heightmap_resolution)), 1)
    prev_edge_ratio = _get_edge_occupancy_ratio(prev_occupancy_mask, edge_margin_pixels)
    next_edge_ratio = _get_edge_occupancy_ratio(next_occupancy_mask, edge_margin_pixels)
    edge_penalty = max(next_edge_ratio - prev_edge_ratio, 0.0)

    grasp_q_gain_global = 0.0
    grasp_q_gain_global_score = 0.0
    grasp_q_gain_local = 0.0
    grasp_q_gain_local_score = 0.0
    roi_coverage = 0.0
    if prev_grasp_predictions is not None and next_grasp_predictions is not None:
        prev_grasp_value_map = np.max(prev_grasp_predictions, axis=0)
        next_grasp_value_map = np.max(next_grasp_predictions, axis=0)
        grasp_q_gain_global = float(np.max(next_grasp_predictions) - np.max(prev_grasp_predictions))
        grasp_q_gain_global_score = _normalize_positive_gain(grasp_q_gain_global, 0.25)

        push_length_pixels = max(int(round(push_length / heightmap_resolution)), 1)
        push_width_pixels = max(int(round(push_width / heightmap_resolution)), 1)
        roi_margin_pixels = max(int(round(roi_margin / heightmap_resolution)), 0)
        roi_mask = _get_push_action_roi(best_pix_ind, prev_grasp_value_map.shape,
                                        push_length_pixels, push_width_pixels, roi_margin_pixels)

        if np.sum(roi_mask) > 0:
            roi_coverage = float(np.mean(roi_mask > 0))
            prev_local_values = prev_grasp_value_map[roi_mask > 0]
            next_local_values = next_grasp_value_map[roi_mask > 0]
            grasp_q_gain_local = float(np.max(next_local_values) - np.max(prev_local_values))
            grasp_q_gain_local_score = _normalize_positive_gain(grasp_q_gain_local, 0.25)

    helpfulness_score = (
        0.20 * separation_gain +
        0.20 * clearance_gain +
        0.10 * component_gain +
        0.25 * grasp_q_gain_global_score +
        0.15 * grasp_q_gain_local_score -
        0.05 * separation_loss -
        0.03 * clearance_loss -
        0.02 * edge_penalty
    )
    helpfulness_score = float(np.clip(helpfulness_score, 0.0, 1.0))
    metrics = {
        'prev': prev_metrics,
        'next': next_metrics,
        'separation_gain': separation_gain,
        'clearance_gain': clearance_gain,
        'component_gain': component_gain,
        'separation_loss': separation_loss,
        'clearance_loss': clearance_loss,
        'edge_penalty': edge_penalty,
        'prev_edge_ratio': prev_edge_ratio,
        'next_edge_ratio': next_edge_ratio,
        'grasp_q_gain_global': grasp_q_gain_global,
        'grasp_q_gain_global_score': grasp_q_gain_global_score,
        'grasp_q_gain_local': grasp_q_gain_local,
        'grasp_q_gain_local_score': grasp_q_gain_local_score,
        'roi_coverage': roi_coverage,
    }

    return helpfulness_score, metrics


# Get rotation matrix from euler angles
def euler2rotm(theta):
    R_x = np.array([[1,         0,                  0                   ],
                    [0,         math.cos(theta[0]), -math.sin(theta[0]) ],
                    [0,         math.sin(theta[0]), math.cos(theta[0])  ]
                    ])
    R_y = np.array([[math.cos(theta[1]),    0,      math.sin(theta[1])  ],
                    [0,                     1,      0                   ],
                    [-math.sin(theta[1]),   0,      math.cos(theta[1])  ]
                    ])         
    R_z = np.array([[math.cos(theta[2]),    -math.sin(theta[2]),    0],
                    [math.sin(theta[2]),    math.cos(theta[2]),     0],
                    [0,                     0,                      1]
                    ])            
    R = np.dot(R_z, np.dot( R_y, R_x ))
    return R


# Checks if a matrix is a valid rotation matrix.
def isRotm(R) :
    Rt = np.transpose(R)
    shouldBeIdentity = np.dot(Rt, R)
    I = np.identity(3, dtype = R.dtype)
    n = np.linalg.norm(I - shouldBeIdentity)
    return n < 1e-6
 
 
# Calculates rotation matrix to euler angles
def rotm2euler(R) :
 
    assert(isRotm(R))

    sy = math.sqrt(R[0,0] * R[0,0] +  R[1,0] * R[1,0])
    singular = sy < 1e-6

    if  not singular :
        x = math.atan2(R[2,1] , R[2,2])
        y = math.atan2(-R[2,0], sy)
        z = math.atan2(R[1,0], R[0,0])
    else :
        x = math.atan2(-R[1,2], R[1,1])
        y = math.atan2(-R[2,0], sy)
        z = 0
 
    return np.array([x, y, z])


def angle2rotm(angle, axis, point=None):
    # Copyright (c) 2006-2018, Christoph Gohlke

    sina = math.sin(angle)
    cosa = math.cos(angle)
    axis = axis/np.linalg.norm(axis)

    # Rotation matrix around unit vector
    R = np.diag([cosa, cosa, cosa])
    R += np.outer(axis, axis) * (1.0 - cosa)
    axis *= sina
    R += np.array([[ 0.0,     -axis[2],  axis[1]],
                      [ axis[2], 0.0,      -axis[0]],
                      [-axis[1], axis[0],  0.0]])
    M = np.identity(4)
    M[:3, :3] = R
    if point is not None:

        # Rotation not around origin
        point = np.array(point[:3], dtype=np.float64, copy=False)
        M[:3, 3] = point - np.dot(R, point)
    return M


def rotm2angle(R):
    # From: euclideanspace.com

    epsilon = 0.01 # Margin to allow for rounding errors
    epsilon2 = 0.1 # Margin to distinguish between 0 and 180 degrees

    assert(isRotm(R))

    if ((abs(R[0][1]-R[1][0])< epsilon) and (abs(R[0][2]-R[2][0])< epsilon) and (abs(R[1][2]-R[2][1])< epsilon)):
        # Singularity found
        # First check for identity matrix which must have +1 for all terms in leading diagonaland zero in other terms
        if ((abs(R[0][1]+R[1][0]) < epsilon2) and (abs(R[0][2]+R[2][0]) < epsilon2) and (abs(R[1][2]+R[2][1]) < epsilon2) and (abs(R[0][0]+R[1][1]+R[2][2]-3) < epsilon2)):
            # this singularity is identity matrix so angle = 0
            return [0,1,0,0] # zero angle, arbitrary axis

        # Otherwise this singularity is angle = 180
        angle = np.pi
        xx = (R[0][0]+1)/2
        yy = (R[1][1]+1)/2
        zz = (R[2][2]+1)/2
        xy = (R[0][1]+R[1][0])/4
        xz = (R[0][2]+R[2][0])/4
        yz = (R[1][2]+R[2][1])/4
        if ((xx > yy) and (xx > zz)): # R[0][0] is the largest diagonal term
            if (xx< epsilon):
                x = 0
                y = 0.7071
                z = 0.7071
            else:
                x = np.sqrt(xx)
                y = xy/x
                z = xz/x
        elif (yy > zz): # R[1][1] is the largest diagonal term
            if (yy< epsilon):
                x = 0.7071
                y = 0
                z = 0.7071
            else:
                y = np.sqrt(yy)
                x = xy/y
                z = yz/y
        else: # R[2][2] is the largest diagonal term so base result on this
            if (zz< epsilon):
                x = 0.7071
                y = 0.7071
                z = 0
            else:
                z = np.sqrt(zz)
                x = xz/z
                y = yz/z
        return [angle,x,y,z] # Return 180 deg rotation

    # As we have reached here there are no singularities so we can handle normally
    s = np.sqrt((R[2][1] - R[1][2])*(R[2][1] - R[1][2]) + (R[0][2] - R[2][0])*(R[0][2] - R[2][0]) + (R[1][0] - R[0][1])*(R[1][0] - R[0][1])) # used to normalise
    if (abs(s) < 0.001):
        s = 1 

    # Prevent divide by zero, should not happen if matrix is orthogonal and should be
    # Caught by singularity test above, but I've left it in just in case
    angle = np.arccos(( R[0][0] + R[1][1] + R[2][2] - 1)/2)
    x = (R[2][1] - R[1][2])/s
    y = (R[0][2] - R[2][0])/s
    z = (R[1][0] - R[0][1])/s
    return [angle,x,y,z]


# Cross entropy loss for 2D outputs
class CrossEntropyLoss2d(nn.Module):

    def __init__(self, weight=None, size_average=True):
        super(CrossEntropyLoss2d, self).__init__()
        self.nll_loss = nn.NLLLoss2d(weight, size_average)

    def forward(self, inputs, targets):
        return self.nll_loss(F.log_softmax(inputs, dim=1), targets)













