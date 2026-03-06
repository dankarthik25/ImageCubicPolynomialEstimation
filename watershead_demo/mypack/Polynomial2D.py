# adafdfd
import numpy # as np
import Polynomial1D

# Cal x_idx, y_idx corespondnly
class Polynomial2D:
    def __int__():
        pass

    def feature2d_given_XY(x,y):    
        # set x min  to 0, and y min to 0 to reduce x^3,y^3 weight to inf
        """
         image = c_{00} + c_{10} x + c_{01} y +  c_{20} x^2 +  c_{11} xy  +c_{02} y^2 + 
             c_{30} x^3 + c_{21} x^2 y + c_{12} x y^2 + c_{03} y^3 +
             c_{31} x^3 y + c_{22} x^2 y^2 + c_{13} x y^3  + 
             c_{32} x^3 y^2 + c_{23} x^2 y^3 + c_{33} x^3 y^3
         i =[1 x y x2 xy y2 x3 x2y xy2 y3 x3y x2y2 xy3 x2y3 x3y2 x3y3][c00 c10 c01 c20 c11 c02 c30 c21 c12 c03 c31 c22 c13 c32 c23 c33}]^T
                                                             I = X_F . C
        """
        
        if not x.size ==y.size:
            print("X_idx and Y_idx should be equal ")
            return False
        X_F = numpy.zeros((x.size,16), dtype='uint') # there are 16 x and y combination are present in X_F
        X_F[:, 0] = numpy.ones((x.size,1),dtype='uint').flatten()
        X_F[:, 1] = (x).flatten() 
        X_F[:, 2] = (y).flatten()
        X_F[:, 3] = (x**2).flatten()
        X_F[:, 4] = (x * y).flatten()
        X_F[:, 5] = (y**2).flatten()
        X_F[:, 6] = (x**3).flatten()
        X_F[:, 7] = (x**2 * y).flatten()
        X_F[:, 8] = (x * y**2).flatten()
        X_F[:, 9] = (y**3).flatten()
        X_F[:, 10] =( x**3 * y).flatten()
        X_F[:, 11] =( x**2 * y**2).flatten()
        X_F[:, 12] =( x * y**3).flatten()
        X_F[:, 13] =( x**3 * y**2).flatten()
        X_F[:, 14] =( x**2 * y**3).flatten()
        X_F[:, 15] =( x**3 * y**3).flatten()
        return X_F    
        
    def Estimate_given_XF(X_F,y, method='ols'):
        # y = Polynomial2D.image2D_2_array1D(block_img)
        # X_F,x,y = Polynomial2D.feature2D(block_img.shape[0],block_img.shape[1])
        if method == 'ols':
            C, y_hat = Polynomial1D.train_ols(X_F,y)
        elif method =='wls':
            C, y_hat = Polynomial1D.train_wls(X_F,y,epochs =10)
            
        r2, sse, tss = Polynomial1D.r2_score(y, y_hat)
        # print(f"R2 score = {r2},\t SSE = {sse},\t TSS ={tss}")
        # block_img_hat = Polynomial2D.array1D_2_image2D(I_hat,block_img.shape[0],block_img.shape[1])
        return y_hat, C, r2
        
    def CubicSpline_parameter(img,label_img):
        C_red = numpy.zeros((numpy.max(label_img),16), dtype=numpy.float32)
        C_green = numpy.zeros((numpy.max(label_img),16), dtype=numpy.float32)
        C_blue = numpy.zeros((numpy.max(label_img),16), dtype=numpy.float32)
        watershed_label_img = numpy.zeros_like(img)
        label_region_idx  = 1 # 
        for label_region_idx in range(numpy.min(label_img) ,numpy.max(label_img)+1):
            bool_array = (label_img==label_region_idx) # boolean_array = numpy.array([False, True, False, True, False])
            X_idx, Y_idx = numpy.where(bool_array)
       
            # print(X_idx, Y_idx )# >>> [ 0  0  0 ... 66 66 66] [ 0  1  2 ... 22 23 24]
            # label_img[X_idx,Y_idx]
            r_val = img[X_idx,Y_idx,0] ;g_val = img[X_idx,Y_idx,1];b_val = img[X_idx,Y_idx,2]
            label_region_median_color_idx = numpy.uint8([numpy.median(r_val), numpy.median(g_val), numpy.median(b_val)])
            watershed_label_img[X_idx,Y_idx,0]= label_region_median_color_idx[0];
            watershed_label_img[X_idx,Y_idx,1]= label_region_median_color_idx[1];
            watershed_label_img[X_idx,Y_idx,2]= label_region_median_color_idx[2];
            # plt.imshow(watershed_label_img)
        
            # print(label_region_idx,len(X_idx))
            if len(X_idx) <32: # there are 16 point to computer cubic spline
                # print(len(X_idx))
                cubicSpline_img[X_idx,Y_idx,0]= label_region_median_color_idx[0];
                cubicSpline_img[X_idx,Y_idx,1]= label_region_median_color_idx[1];
                cubicSpline_img[X_idx,Y_idx,2]= label_region_median_color_idx[2];
                
                C_red[label_region_idx-1,0]   = label_region_median_color_idx[0]
                C_red[label_region_idx-1,4]   = 1 
                
                C_green[label_region_idx-1,0] = label_region_median_color_idx[1]
                C_green[label_region_idx-1,4]   = 1        
                
                C_blue[label_region_idx-1,0]   = label_region_median_color_idx[2]        
                C_blue[label_region_idx-1,4]   = 1               
            else:    
                # X_idx = X_idx - )
                # Y_idx = Y_idx             
                # print(len(X_idx))
                XF = Polynomial2D.feature2d_given_XY(X_idx-numpy.min(X_idx),Y_idx - numpy.min(Y_idx))
                r_hat, Cr, r2 = Polynomial2D.Estimate_given_XF(XF,r_val, method='ols')
                g_hat, Cg, r2 = Polynomial2D.Estimate_given_XF(XF,g_val, method='ols')
                b_hat, Cb, r2 = Polynomial2D.Estimate_given_XF(XF,b_val, method='ols')
        
                # block_img_hat, C, r2 = Polynomial2D.GridBlockEstimate(block_img, method='wls')
                # x_param, y_param =
        
                # x_param, y_param = Polynomial2D.reduce_parameters(Cr) # convert 16 parameter to 8 parameter
                # C_red[label_region_idx-1,0:4] = x_param        
                # C_red[label_region_idx-1,4:] = y_param        
                C_red[label_region_idx-1,:] = Cr
                # print("Red")
                
                # x_param, y_param =Polynomial2D.reduce_parameters(Cg) # convert 16 parameter to 8 parameter
                C_green[label_region_idx-1,:] = Cg
                # C_green[label_region_idx-1,0:4] = x_param        
                # C_green[label_region_idx-1,4:] = y_param                
                # print("Green")
                
                # x_param, y_param =Polynomial2D.reduce_parameters(Cb) # convert 16 parameter to 8 parameter
                C_blue[label_region_idx-1,:] = Cb
                # C_blue[label_region_idx-1,0:4] = x_param        
                # C_blue[label_region_idx-1,4:] = y_param                
                # print("Blue")        
        
                # C_region_idx = [Cr,Cg,Cb]
                
                cubicSpline_img[X_idx,Y_idx,0]= r_hat;
                cubicSpline_img[X_idx,Y_idx,1]= g_hat;
                cubicSpline_img[X_idx,Y_idx,2]= b_hat;
                
        return cubicSpline_img,watershed_label_img,C_red,C_green,C_blue            

    def generate_img_C16(label_img,label_red,label_green, label_blue):
        img_hat = numpy.zeros((label_img.shape[0],label_img.shape[1],3))
        # img_hat.shape
        for label_region_idx in range(numpy.min(label_img) ,numpy.max(label_img)+1):
            bool_array = (label_img==label_region_idx) # boolean_array = numpy.array([False, True, False, True, False])
            X_idx, Y_idx = numpy.where(bool_array)
            x = X_idx -numpy.min(X_idx)
            y = Y_idx -numpy.min(Y_idx)    
            C_red = label_red[label_region_idx-1,:]
            C_green = label_green[label_region_idx-1,:]    
            C_blue = label_blue[label_region_idx-1,:]    
            
            # r_hat = (C_red[0] + C_red[1]*x + C_red[2]*x**2 + C_red[3]*x**3 ) *(C_red[4] + C_red[5]*y + C_red[6]*y**2 + C_red[7]*y**3)
            # g_hat = (C_green[0] + C_green[1]*x + C_green[2]*x**2 + C_green[3]*x**3 ) *(C_green[4] + C_green[5]*y + C_green[6]*y**2 + C_green[7]*y**3)
            # b_hat = (C_blue[0] + C_blue[1]*x + C_blue[2]*x**2 + C_blue[3]*x**3 ) *(C_blue[4] + C_blue[5]*y + C_blue[6]*y**2 + C_blue[7]*y**3)
        
            XF = Polynomial2D.feature2d_given_XY(X_idx-numpy.min(X_idx),Y_idx - numpy.min(Y_idx))
            r_hat = Polynomial1D.predict(XF,C_red)
            g_hat = Polynomial1D.predict(XF,C_green)
            b_hat = Polynomial1D.predict(XF,C_blue)    
            
            img_hat[X_idx,Y_idx,0] = r_hat
            img_hat[X_idx,Y_idx,1] = g_hat
            img_hat[X_idx,Y_idx,2] = b_hat    
        return img_hat
        
    
    def image2D_2_array1D(numpy_image):
        # numpy_image is grayscale image 
        x_width, y_width = numpy_image.shape
        I = numpy.zeros((x_width*y_width,1), dtype='uint8')
        for idx in range(x_width*y_width):
            I[idx] = numpy_image[int(idx/y_width), idx%y_width]
        return I
    
    def array1D_2_image2D(I,x_width, y_width):
        if I.size != x_width * y_width:
            print("Error the  sizeof(Image_1D) should be equal to x_width * y_width")
            return False
        img_new = numpy.zeros((x_width,y_width), dtype='uint8')
        I = I.flatten()
        for idx in range(I.size):
            img_new[int(idx/y_width), idx%y_width]=I[idx]
        return img_new
    
    def feature2D(x_width,y_width):
        """
         image = c_{00} + c_{10} x + c_{01} y +  c_{20} x^2 +  c_{11} xy  +c_{02} y^2 + c_{30} x^3 + c_{21} x^2 y + c_{12} x y^2 + c_{03} y^3 + c_{31} x^3 y + c_{22} x^2 y^2 + c_{13} x y^3  + c_{32} x^3 y^2 + c_{23} x^2 y^3 + c_{33} x^3 y^3
         i =[1 x y x2 xy y2 x3 x2y xy2 y3 x3y x2y2 xy3 x2y3 x3y2 x3y3][c00 c10 c01 c20 c11 c02 c30 c21 c12 c03 c31 c22 c13 c32 c23 c33}]^T
                                                             I = X_F . C
        """
        
        # x_width = 32 # feature_height, 
        # y_width = 32 # feature_width ,      
        # x is x index in a 2D image
        x = numpy.zeros((x_width*y_width,1), dtype='uint')   # >>> array([[0., 0., 0.],
        # y is y index in a 2D image
        y = numpy.zeros((x_width*y_width,1), dtype='uint')   # >>> array([[0., 0., 0.],
        # Cal x_idx, y_idx corespondnly
        for idx in range(x_width*y_width):
            x[idx] = int(idx/y_width)  # 0 index is x index 
            y[idx] = idx%y_width       # 1 index is y index
        
        
        X_F = numpy.zeros((x_width*y_width,16), dtype='uint') # there are 16 x and y combination are present in X_F
        
        X_F[:, 0] = numpy.ones((x_width*y_width,1),dtype='uint').flatten()
        X_F[:, 1] = (x).flatten() 
        X_F[:, 2] = (y).flatten()
        X_F[:, 3] = (x**2).flatten()
        X_F[:, 4] = (x * y).flatten()
        X_F[:, 5] = (y**2).flatten()
        X_F[:, 6] = (x**3).flatten()
        X_F[:, 7] = (x**2 * y).flatten()
        X_F[:, 8] = (x * y**2).flatten()
        X_F[:, 9] = (y**3).flatten()
        X_F[:, 10] =( x**3 * y).flatten()
        X_F[:, 11] =( x**2 * y**2).flatten()
        X_F[:, 12] =( x * y**3).flatten()
        X_F[:, 13] =( x**3 * y**2).flatten()
        X_F[:, 14] =( x**2 * y**3).flatten()
        X_F[:, 15] =( x**3 * y**3).flatten()
        return X_F, x, y
    # I = image2D_2_array1D(numpy_image)
    # print(I.shape,I.size)
    
    # img_new = array1D_2_image2D(I,numpy_image.shape[0], numpy_image.shape[1])
    # plt.imshow(img_new)

    def GridBlockEstimate(block_img, method='ols'):
        I = Polynomial2D.image2D_2_array1D(block_img)
        X_F,x,y = Polynomial2D.feature2D(block_img.shape[0],block_img.shape[1])
        if method == 'ols':
            C, I_hat = Polynomial1D.train_ols(X_F,I)
        elif method =='wls':
            C, I_hat = Polynomial1D.train_wls(X_F,I,epochs =10)
            
        r2, sse, tss = Polynomial1D.r2_score(I, I_hat)
        print(f"R2 score = {r2},\t SSE = {sse},\t TSS ={tss}")
        block_img_hat = Polynomial2D.array1D_2_image2D(I_hat,block_img.shape[0],block_img.shape[1])
        return block_img_hat, C, r2

    
        # block_width = 32
        # block_img = numpy_image[0:block_width, 0:block_width]

    def beta2_dxdy(C):
        c =C.flatten()
        c00 = c[0]; c10 = c[1]; c01 = c[2]; c20 = c[3]; c11 = c[4]; c02 = c[5]; c30  = c[6] ; c21 = c[7]; 
        c12 = c[8]; c03 = c[9]; c31 = c[10]; c22 =c[11]; c13 =c[12]; c32 = c[13]; c23 = c[14]; c33 = c[15]
        dc_x= numpy.array([c10, 2*c20, c11, 3*c30, 2*c21, c12, 0, 3*c31, 2*c22, c13, 0, 3*c23,2*c23, 0, 0, 0])
        dc_y = numpy.array([c01, c11, 2*c02, c21, 2*c12, 3*c03, c31, 2*c22,3*c13,0, 2*c23,3*c23, 0, 0, 0, 0])
        # print(dc_x.shape, dc_y.shape) # check shape
        return dc_x, dc_y        

    def gradent2D(X_F,C,block_width):
        dC_x, dC_y = Polynomial2D.beta2_dxdy(C)
        dI_x = Polynomial1D.predict(X_F,dC_x)
        dI_y = Polynomial1D.predict(X_F,dC_y)
        dI_mag = numpy.sqrt(dI_x**2 + dI_y**2)
        dI_ang = dI_y/dI_x
        img_di_mag = Polynomial2D.array1D_2_image2D(dI_mag,block_width[0], block_width[1])
        img_di_ang = Polynomial2D.array1D_2_image2D(dI_ang,block_width[0], block_width[1])
        return img_di_mag, img_di_ang


    def reduce_parameters(C):
        # print(C.ndim ,C.shape)
        if C.ndim ==1 and C.shape[0]==16:
            # print
            C_temp = [
                [C[0],C[2],C[5],C[9]],
                [C[1],C[4],C[8],C[12]],
                [C[3],C[7],C[11],C[14]],
                [C[6],C[10],C[13],C[15]]
            ]
            C = C_temp 
        elif C.ndim ==2 and (C.shape[0] == C.shape[1]) and (C.shape[0] == 16) :
            pass
        else:
            return -1
            
        U, D, VT = numpy.linalg.svd(C)
        L = numpy.sqrt(D)
        A_par = numpy.matmul(U, numpy.diag(L))
        x_param =numpy.sum(A_par,axis=1) 
            
        B_par = numpy.matmul(numpy.transpose(VT), numpy.diag(L))
        y_param = numpy.sum(B_par,axis=1) 
        # print(f"{x_param[0]} + {x_param[1]} x + {x_param[2]} x**2" )      
        # print(f"{y_param[0]} + {y_param[1]} y + {y_param[2]} y**2" )      
        print(x_param)
        return x_param, y_param
            
    # reduce_parameters(C)
