import numpy as np
import cv2
from skimage.segmentation import mark_boundaries # search alternative with cv2 
import matplotlib.pyplot as plt

class label_merge: # require numpy,cv2
    def __init__():
        pass
        
    def get_sorted_details(label_hat):
        NoOfPixel = list()
        for label_region_idx in range(np.min(label_hat) ,np.max(label_hat)+1):
            bool_array = (label_hat==label_region_idx) # boolean_array = np.array([False, True, False, True, False])
            X_idx, Y_idx = np.where(bool_array)
            # print(f"Label Index: {label_region_idx-1} , No.of Pixel: {len(X_idx)} X[{np.min(X_idx)}:{np.max(X_idx)}], Y [{np.min(Y_idx)}:{np.max(Y_idx)}]")
            # print(X_idx)
            # print(Y_idx)
            NoOfPixel.append(len(X_idx)) # index = label_hat -1 (start with zero)
            # print(f"For Label ID: {label_region_idx-1} as total pixels : {len(X_idx)}") # label start at 1 but index start at 0
        
        NoOfPixel = np.array(NoOfPixel)
        sorted_label_list = np.argsort(NoOfPixel)
        sorted_label_pixel_list = NoOfPixel[sorted_label_list]
        # idx=0; print(f"Lable id:{sorted_label_list[idx]},and No.of Pixel: {sorted_label_pixel_list[idx]}")    
        return sorted_label_list, sorted_label_pixel_list
    
    def get_min_neighbourhood_region(label_hat,label_region_idx,img):
        bool_array = (label_hat==label_region_idx) # boolean_array = np.array([False, True, False, True, False])
        X_idx, Y_idx = np.where(bool_array)
        # print(X_idx,Y_idx)
        width = 2 # for w =1 ; some time it is showing no neighbourhood region which is false
        neighbourhood_region = set()
        for idx in range(0,len(X_idx)):
            x_start = X_idx[idx] - width
            x_end = X_idx[idx] + width
            y_start = Y_idx[idx] - width
            y_end = Y_idx[idx] + width
            
            if x_start <0:
                x_start = 0
            if y_start <0:
                y_start = 0
            
            if x_end > label_hat.shape[0] -1:
                x_end = label_hat.shape[0] -1
            
            if y_end > label_hat.shape[1] -1:
                y_end = label_hat.shape[1] -1
                
            neighbourhood_region = neighbourhood_region.union(set((label_hat[x_start:x_end,y_start:y_end]).flatten()))
        
        # print(neighbourhood_region)
        neighbourhood_region = np.array(list(neighbourhood_region.difference(set([label_hat[X_idx[0],Y_idx[0]]]))))
        # print('List of Neighbourhood Region:',neighbourhood_region)
        
        distance_color = list()
        label_region_color_median = np.median(img[X_idx,Y_idx,:],axis=0)
        
        for n_region_idx in neighbourhood_region:
            bool_array = (label_hat==n_region_idx) # boolean_array = np.array([False, True, False, True, False])
            X_idx, Y_idx = np.where(bool_array)
            distance_color.append(np.sqrt((np.average((np.median(img[X_idx,Y_idx,:],axis=0) - label_region_color_median )**2))) )
        
        # print('Color/Intesity Distance between Neighbour region',distance_color)
        min_distance_intensity = min(distance_color)
        min_distance_label = neighbourhood_region[distance_color.index(min(distance_color))]
        # print("Min Color/Intesity Distance: ",min_distance_intensity,"and its Label Index: ",min_distance_label)
        return min_distance_label, min_distance_intensity
    
    def merge(segments,img, min_intensity=50,min_pixels=256):
        label_update = segments.copy()-1 # our sorted label index start with 0 but segment start with 1
        sorted_label_list, sorted_label_pixel_list = label_merge.get_sorted_details(label_update)
        # del_label_list  = list()    
        
        for label_region_idx in sorted_label_list:
            min_distance_label, min_distance_intensity = label_merge.get_min_neighbourhood_region(label_update,label_region_idx,img)
            
            index_label_region_idx = np.where(sorted_label_list == label_region_idx)[0][0]
            index_min_distance_label = np.where(sorted_label_list == min_distance_label)[0][0]    
        
            if min_distance_intensity < min_intensity and sorted_label_pixel_list[index_label_region_idx] < min_pixels :
            # merge only if intensity difference is small(<50) and region size is small(<64)
                # print(f"Update:min_intensity={min_distance_intensity:2.2f}, min_pixles={sorted_label_pixel_list[index_label_region_idx]}  sorted index, {index_label_region_idx}, {index_min_distance_label}")                        
        
                
                # print(f"Lable id:{label_region_idx},and No.of Pixel: {sorted_label_pixel_list[index_label_region_idx]}")
                # print(f"Lable id:{min_distance_label},and No.of Pixel {sorted_label_pixel_list[index_min_distance_label]}")
                
                # increment sorted_label_pixel_list[index_min_distance_label] += sorted_label_pixel_list[index_label_region_idx]
                sorted_label_pixel_list[index_min_distance_label] += sorted_label_pixel_list[index_label_region_idx]
                
                # del_label_list.append(index_label_region_idx) # if intensity <125
                # print(index_label_region_idx)
                
                # lable_img update : replace label_region_idx with min_distance_label
                bool_array = (label_update==label_region_idx) # boolean_array = np.array([False, True, False, True, False])
                # label_update.
                label_update[bool_array] = min_distance_label
                # after for loop end ;# 
            else:
                index_label_region_idx = np.where(sorted_label_list == label_region_idx)[0][0]
                index_min_distance_label = np.where(sorted_label_list == min_distance_label)[0][0]        
                # print(f"NO-Update:min_intensity={min_distance_intensity:2.2f}, min_pixles={sorted_label_pixel_list[index_label_region_idx]}  sorted index, {index_label_region_idx}, {index_min_distance_label}")                        
        return label_update        
    def plot_cv2(segments,img,min_intensity=50,min_pixels=256):
        label_update = label_merge.merge(segments,img,min_intensity=min_intensity,min_pixels=min_pixels)
        seg_input  = mark_boundaries(img,label_hat)
        seg_out = mark_boundaries(img,label_update)
        combined = np.hstack((seg_input, seg_out))
        cv2.imshow(f"Min Intensity:{min_intensity} and min Pixels in region:{min_pixels}", combined)
        cv2.waitKey(0)
        cv2.destroyAllWindows()        

    def gui(img,segments):
        window_name = "Label Merge GUI"
        cv2.namedWindow(window_name)
        
        def nothing(x):
            pass
        
        cv2.createTrackbar("Min Pixels in label", window_name, 64, 4096, nothing) # 8x8 to 64x64 in av1 block grid size default 16x16=256
        cv2.createTrackbar("Min Intensity", window_name, 0, 255, nothing)
        
        while True:
            min_intensity = cv2.getTrackbarPos("Min Intensity", window_name) 
            min_pixels = cv2.getTrackbarPos("Min Pixels in label", window_name) 
        
            label_update = label_merge.merge(segments,img,min_intensity=min_intensity,min_pixels=min_pixels)
            seg_input  = mark_boundaries(img,segments)
            seg_out = mark_boundaries(img,label_update)
            combined = np.hstack((seg_input, seg_out))
            cv2.imshow(window_name, combined)
        
            if cv2.waitKey(1) & 0xFF == 27:
                break # ESC key
        
        cv2.destroyAllWindows()

