import numpy as np
from scipy import ndimage as ndi
from skimage.measure import regionprops


def neighbor_equal(array, owners):
    good=np.zeros(owners.shape,dtype=bool)
    good[1:,:] |= array[:-1,:] == owners[1:,:]
    good[:-1,:] |= array[1:,:] == owners[:-1,:]
    good[:,1:] |= array[:,:-1] == owners[:,1:]
    good[:,:-1] |= array[:,1:] == owners[:,:-1]
    return good


def growth_context(native, raw):
    sm=ndi.gaussian_filter(raw.astype(np.float32),.55)
    signal=sm-ndi.gaussian_filter(sm,8.0)
    distance,indices=ndi.distance_transform_edt(native==0,return_indices=True)
    owner=native[tuple(indices)]
    targets=regionprops(native)
    core=np.zeros(int(native.max())+1,dtype=np.float32)
    noise=np.zeros_like(core)
    for obj in targets:
        yy,xx=obj.coords.T
        core[obj.label]=max(float(np.percentile(signal[yy,xx],80)),0.0)
        y1,x1,y2,x2=obj.bbox
        wh=np.s_[max(y1-7,0):min(y2+7,native.shape[0]),max(x1-7,0):min(x2+7,native.shape[1])]
        ring=(owner[wh]==obj.label)&(distance[wh]>=4)&(distance[wh]<=7)
        values=signal[wh][ring]
        if len(values):
            med=np.median(values)
            noise[obj.label]=max(0.0,float(med))+1.5*1.4826*float(np.median(np.abs(values-med)))
    return signal,distance,owner,core[owner],noise[owner]


def refine(native, ctx, radius, fraction):
    if radius==0:
        return native
    signal,distance,owner,reference,noise=ctx
    # Only claim new pixels when the local signal supports the nearest existing label.
    eligible=(native==0)&(distance<=radius+1e-9)&(owner>0)&(signal>np.maximum(fraction*reference,noise))
    result=native.copy()
    # Four-connected dilation with a neighbor of the same label keeps grown pixels linked to their own seed.
    for _ in range(int(np.ceil(2*radius))):
        take=eligible&(result==0)&neighbor_equal(result,owner)
        if not np.any(take):
            break
        result[take]=owner[take]
    return result


def add_supported_instances(raw, main, candidates, cfg):
    settings=cfg["raw_confirmation"]
    pixel=cfg["native_pixel_size_um_in_this_dataset"]
    med_reference=max(1.,float(np.percentile(raw,settings["field_raw_reference_percentile"])))
    centroid_list=np.array([p.centroid for p in regionprops(main)]).reshape(-1,2)
    result=main.copy()
    new_id=int(result.max())+1
    decisions=[]
    for prop in regionprops(candidates):
        area=prop.area*pixel**2
        if area < settings["min_candidate_area_um2"] or area > settings["max_candidate_area_um2"]:
            continue
        if prop.solidity < settings["min_solidity"] or prop.eccentricity > settings["max_eccentricity"]:
            continue
        yy,xx=prop.coords.T
        free=result[yy,xx]==0
        if 1.-np.mean(free)>settings["max_main_area_overlap"]:
            continue
        yy_free,xx_free=yy[free],xx[free]
        if len(yy_free)*pixel**2 < settings["min_added_area_um2"]:
            continue
        center=np.array([yy_free.mean(),xx_free.mean()])
        if len(centroid_list) and np.linalg.norm(centroid_list-center,axis=1).min()*pixel <= settings["min_existing_centroid_distance_um"]+1e-12:
            continue
        radius=np.sqrt(prop.area/np.pi)
        low,high=settings["background_ring_radius_multiples"]
        cy,cx=prop.centroid
        margin=int(np.ceil((high+.05)*radius))
        y0,x0=max(int(cy)-margin,0),max(int(cx)-margin,0)
        y1,x1=min(int(cy)+margin+1,raw.shape[0]),min(int(cx)+margin+1,raw.shape[1])
        y,x=np.ogrid[y0:y1,x0:x1]
        d=np.hypot(y-cy,x-cx)
        band=raw[y0:y1,x0:x1][(d>=low*radius)&(d<=high*radius)]
        if len(band)==0:
            continue
        background=float(np.median(band))
        sigma_noise=1.4826*float(np.median(np.abs(band.astype(float)-background)))
        inside=float(np.median(raw[yy,xx]))
        if inside/med_reference < settings["min_raw_median_fraction"]:
            continue
        if inside-background < max(settings["min_contrast_fraction"]*med_reference,
                                     settings["noise_MAD_multiplier"]*sigma_noise):
            continue
        result[yy_free,xx_free]=new_id
        centroid_list=np.vstack([centroid_list,center])
        decisions.append(dict(label_id=new_id,low_threshold_label=prop.label,
            centroid_x_px=float(center[1]),centroid_y_px=float(center[0]),area_px2=int(len(yy_free)),
            area_um2=float(len(yy_free)*pixel**2),raw_median=inside,local_background=background,
            raw_reference=med_reference,local_MAD_sigma=sigma_noise))
        new_id+=1
    assert np.array_equal(main[main>0],result[main>0])
    return result,decisions
