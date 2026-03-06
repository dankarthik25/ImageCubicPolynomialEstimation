import numpy as np

def get_filter_index(idx,filter_width,img_width):    
    if (filter_width%2  == 0):
        print(f"filter_width should be odd: {filter_width}")
        return -1 
    mid = int( (filter_width-1)/2)
        
    # No padding slidding window is fixed
    # Slidding window is changing
    # start_w = idx-(3*sigma)-1
    start_w = idx-mid-1    
    # end_w = idx+(3*sigma)+2
    end_w = idx+mid+1    
    if idx <= mid:
    #             print('Starting padding')
        start_w = 0
        end_w = idx + mid +1
        slid_start_w = mid  - idx
        slid_end_w= filter_width
    elif idx >= (img_width -mid-1):
    #             print('Ending padding')
        start_w = idx-mid
        end_w = img_width
        slid_start_w = 0
        slid_end_w= mid  + img_width -idx
    elif idx >mid and idx <(img_width -mid -1):
    #             print('No padding')
        start_w = idx-mid
        end_w = idx+mid +1
        slid_start_w = 0
        slid_end_w= filter_width
    #             print(i, "start:",start_w, 'end_w:', end_w)
    #         print("i=",i, "signal", "start:",start_w, 'end_w:', end_w)
    #         print("i=",i, "Filter slider","slid_start:",slid_start_w, 'slid_end_w:', slid_end_w)

    return start_w, end_w, slid_start_w, slid_end_w

def gauss_1dfilter(sigma):
#    import numpy as np
    # width of filter  =  3* sigma +1 => implices always odd number
    mid = int((3*sigma+1))
    diameter = 2*mid +1
#     print(sigma, mid, diameter)
    gaussian_1Dfilter = np.zeros((diameter))
    for i in range(0,diameter):
        gaussian_1Dfilter[i] =  1.0 /(sigma * np.sqrt(2*np.pi)) * np.exp( -( (i-mid)**2 /(2*sigma**2) ))
    gaussian_1Dfilter = gaussian_1Dfilter/ np.sum(gaussian_1Dfilter) # Normallize the filter
    return gaussian_1Dfilter

def gauss_filter_1d(y,sigma): # width = 6 sigma +1 
    gauss_S = create_1dgaussan_filter(sigma)
    # print('gauss_S shape:',gauss_S.shape)
    img_width = y.shape[0]
    y_smooth = np.zeros((y.shape))
    for idx in range(0,img_width):
        start_w, end_w, slid_start_w, slid_end_w = get_filter_index(idx,6*sigma+1,img_width)    
        gauss_t = gauss_S[slid_start_w:slid_end_w]
        y_temp = y[start_w:end_w]

        # print(y_temp.shape,gauss_t.shape)
        accumulator = np.multiply(gauss_t,y_temp) # # element wise multiplication
        result = np.sum(accumulator)/np.sum(gauss_S[slid_start_w:slid_end_w])
        y_smooth[idx] = result
    return y_smooth

def get_gauss_signal(sigma,signal):
    gauss_signal = {}
    gauss_signal['sigma'] = sigma 
    gauss_S = gauss_1dfilter(sigma)
#     gauss_signal['filter'] = gauss_S
    
    filter_w = gauss_S.shape[0]
    smoth_signal = np.zeros((signal.shape))
    img_width = signal.shape[0]

    for i in range(0,img_width):
        # No padding slidding window is fixed
        # Slidding window is changing
        start_w = i-(3*sigma)-1
        end_w = i+(3*sigma)+2
        if i <= 3*sigma:
#             print('Starting padding')
            start_w = 0
            end_w = i + 3* sigma +2
            slid_start_w = 3* sigma +1 - i
            slid_end_w= 6* sigma +3
        elif i >= (img_width -3*sigma-1):
#             print('Ending padding')
            start_w = i-(3*sigma)-1
            end_w = img_width
            slid_start_w = 0
            slid_end_w= 3 *sigma +1 + img_width -i
        elif i >(3*sigma) and i <(img_width -3*sigma -1):
#             print('No padding')
            start_w = i-(3*sigma)-1
            end_w = i+(3*sigma)+2
            slid_start_w = 0
            slid_end_w= 6* sigma +3
#             print(i, "start:",start_w, 'end_w:', end_w)
#         print("i=",i, "signal", "start:",start_w, 'end_w:', end_w)
#         print("i=",i, "Filter slider","slid_start:",slid_start_w, 'slid_end_w:', slid_end_w)

        accumulator = np.multiply(gauss_S[slid_start_w:slid_end_w],signal[start_w:end_w]) # # element wise multiplication
        result = np.sum(accumulator)/np.sum(gauss_S[slid_start_w:slid_end_w])
        smoth_signal[i] = result
    gauss_signal['smoth_signal'] = smoth_signal
    return gauss_signal

def seg_region(diff):
    region_array = np.zeros(diff.shape)
    base_array = np.zeros(diff.shape)
    i =1
    for idx, val in enumerate(diff):
        if val >0 :
            region_array[idx] = i
        else: 
            region_array[idx] = i-1

    return region_array

def get_breakpoint(region_array): # get break point from given region
    break_point_array = []
    break_point_array.append(0)
    pre_val = region_array[0]
    for idx ,val in  enumerate(region_array) :
        if pre_val != val:
#             break_point_array.append(idx-0.5) 
            break_point_array.append(idx) 
            pre_val =val
    break_point_array.append(idx) 
    # last value: should be len(x) but not len(x)-1 because X[0: len(x)-1] will not include last value 
#     print(break_point_array)
    region_tuple_array = []
    for idx in range(1, len(break_point_array)):
        region_tuple_array.append(( break_point_array[idx-1], break_point_array[idx]))
    return region_tuple_array , break_point_array

# # y = [76,90,80,60,55,60,65,75,56,79,21,84,79,100]
# w = int(len(y)/2)  # 2000
# print(len(y), w,y[-1])
# y_reverse = y[::-1]
# # y_padd = np.zeros(2*y.shape[0])
# y_padd = list()
# # y_padd = np.zeros(int(len(y)/2))
# y_padd.extend(y_reverse[w-1:-1])# starting padding [65, 60, 55, 60, 80, 90]
# y_padd.extend(y)
# y_padd.extend(y_reverse[1:w+1]) # end padding  [79, 84, 21, 79, 56, 75, 65]
# # print(y_padd)
# plt.plot(y_padd)
# # f.show()
# y = y_padd # if y is use for curve fitting then it is not a good options  but it can be used for convolution with gaussian filter 
