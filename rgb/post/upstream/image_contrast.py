"""Frozen local contrast detector. No reference, model, network or ID rules."""
import math
import numpy as np
from scipy import ndimage

PARAMETERS = {
    'roi_side_max_baseline_edge_factor': 3., 'roi_side_min_pixels': 24,
    'roi_side_max_pixels': 96, 'background_border_pixels': 3,
    'background_p90_residual_max': 15.,
    'contrast_floor_255': 12., 'contrast_mad_multiplier': 6.,
    'component_connectivity': 8, 'component_pixels_min': 2,
    'component_max_roi_fraction': .05, 'identity_center_margin_pixels': 2.,
    'boundary_padding_pixels': .5, 'rgb_ir_guard_min_iou': .5,
    'background_model': 'least-squares RGB plane on ROI three-pixel border; color Euclidean residual',
    'strong_mask_morphology': 'none; preserve measured native-pixel components',
}

def proposal(image, baseline):
    a = np.asarray(image.convert('RGB'), dtype=float)
    h, w = a.shape[:2]
    b = np.array(baseline)*[w,h,w,h]
    cx, cy = (b[:2]+b[2:])/2
    side = min(96, max(24, int(math.ceil(max(b[2:]-b[:2])*3))))
    roi = [int(math.floor(cx-side/2)), int(math.floor(cy-side/2)),
           int(math.floor(cx-side/2))+side, int(math.floor(cy-side/2))+side]
    result = {'roi': roi, 'status': 'abstain'}
    if roi[0] < 0 or roi[1] < 0 or roi[2] > w or roi[3] > h:
        return {**result, 'reason': 'roi_hits_image_boundary'}
    patch = a[roi[1]:roi[3],roi[0]:roi[2]]
    yy, xx = np.mgrid[:side,:side]
    x = np.stack([xx/side, yy/side, np.ones_like(xx)], axis=-1)
    border = (xx<3)|(yy<3)|(xx>=side-3)|(yy>=side-3)
    fit = np.linalg.lstsq(x[border], patch[border], rcond=None)[0]
    residual = np.linalg.norm(patch-x@fit, axis=-1)
    bg = residual[border]
    median = np.median(bg)
    mad = np.median(np.abs(bg-median))*1.4826
    threshold = max(12., median+6.*max(1., mad))
    result.update(background_median=float(median), background_mad=float(mad),
                  background_p90=float(np.percentile(bg,90)), threshold=float(threshold))
    if np.percentile(bg,90) > 15.:
        return {**result, 'reason': 'background_not_smooth'}
    mask = residual > threshold
    labels, n = ndimage.label(mask, structure=np.ones((3,3), dtype=int))
    components = []
    for label, slices in enumerate(ndimage.find_objects(labels), 1):
        if slices is None:
            continue
        sy, sx = slices
        size = int((labels[sy,sx] == label).sum())
        if size < 2:
            continue
        values = residual[sy,sx][labels[sy,sx] == label]
        components.append({'pixels': size, 'bbox': [sx.start,sy.start,sx.stop,sy.stop],
                           'median_contrast': float(np.median(values)),
                           'max_contrast': float(np.max(values))})
    result['strong_components'] = components
    if len(components) != 1:
        return {**result, 'reason': 'multiple_strong_components' if components else 'no_strong_component'}
    c = components[0]
    x1,y1,x2,y2 = c['bbox']
    if x1 == 0 or y1 == 0 or x2 == side or y2 == side:
        return {**result, 'reason': 'component_hits_roi_boundary'}
    if c['pixels'] > side*side*.05:
        return {**result, 'reason': 'component_too_large_for_point_target'}
    target = np.array([x1+roi[0], y1+roi[1], x2+roi[0], y2+roi[1]],dtype=float)
    pcx,pcy = (target[:2]+target[2:])/2
    if not b[0]-2 <= pcx <= b[2]+2 or not b[1]-2 <= pcy <= b[3]+2:
        return {**result, 'reason': 'component_not_at_frozen_identity_position'}
    target += [-.5,-.5,.5,.5]
    return {**result, 'status': 'proposal', 'reason': 'one_local_high_contrast_component',
            'bbox': (target/[w,h,w,h]).tolist(), 'pixel_bbox': target.tolist(),
            'pixel_center': ((target[:2]+target[2:])/2).tolist(),
            'center_shift_pixels': [float(pcx-cx),float(pcy-cy)]}
