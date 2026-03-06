# from mypack import gaussian_weight, cubic_ols, cubic_wls, cubic_equ_minmax_point,SplitRegion
import numpy as np



class Polynomial1D:
    def __int__():
        pass
    def feature(X,degree):
        """y_hat =  w_0+  w_1 * x + w_2 * x^2+w_3 * x^3  + noise
                 = [ 1 x x^2 x^3 x^4 x^5 ... x^n ][ w_0 w_1 w_3 ... w_n]T  + n
                 =  X_F . beta^T  + n """
        if not isinstance(degree, int):
            print(f"create polynomial feature degree should be integer degree={degree}")
            return -1
        if degree <= 0:
            print(f"create polynomial feature degree should not be <=0, degree={degree}")
            return -1
        X = np.asarray(X, dtype=np.float64).flatten()     # Ensure X is a numpy array and has the correct shape
        X_F = np.ones((len(X), degree + 1), dtype=np.float64)    
        for i in range(1, degree + 1):
            X_F[:, i] = X**i  # Calculate powers of X
        return X_F
    # X_F = Polynomial1D.feature(x,2)
    def feature_c2(X_F,breakpoints,degree=3): 
        if degree !=3: # min degree required is 3
            print("Need to add code for other degree")
            return False
        # breakpoints are also know as knots 
        # breakpoints [x_k0, x_k1, x_k2,...., x_z]
        """y_hat =  a_0+  a_1 * x + a_2 * x^2 + a_3 * x^3  + b_k0 * (x-xk0)^3 + b_k1 * (x-xk1)^3 + .... b_kz * (x-xkz)^3 
        
               x_F = [ 1 x x^2 x^3 (x-x_k0)^3 (x-x_k)^3 ... (x-x_kz)^3 ] 
               parameter = [a_0, a_1, a_2, a_3, b_k0, b_k1, ... ,b_kz]
               
        """
        
        # X_F = CubicSpline.polynomal_feature(t,3)
        x_temp = X_F[:,1]    
        for x_k in breakpoints:
            # x_k = 2.235;
            x_k = int(x_k)
            if 0 <  x_k < X_F.shape[0]: # breakpoint should be inside the Base Region
                tf_k = (x_temp - x_k)**3  # we can optimize cal by moving x3 col(4t Col) to desire col and shift down untill you get desire value 
                tf_k[0:x_k] = 0  
                tf_k = tf_k.reshape(1,X_F.shape[0])
                # print(tf_k,tf_k.shape)
                X_F = np.append(X_F,tf_k.T,axis=1)
        return X_F        #X_FC2
    def feature_c1(X_F,breakpoints,degree=3): 
        if degree !=3: # Min degree required is 2
            print("Need to add code for other degree")
            return False        
        # breakpoints are also know as knots 
        # breakpoints [x_k0, x_k1, x_k2,...., x_z]
        """y_hat =  a_0+  a_1 * x + a_2 * x^2 + a_3 * x^3  + bk0_2 *(x-xk0)^2 + bk0_3 (x-xk0)^3 + bk1_3 * (x-xk1)^3 + .... bkz_3 * (x-xkz)^3 
        
               x_F = [ 1 x x^2 x^3 (x-x_k0)^2 (x-x_k0)^3 (x-x_k1)^2 (x-x_k1)^3 ...(x-x_kz)^2 (x-x_kz)^3 ] 
               parameter = [a_0, a_1, a_2, a_3, bk0_2,bk0_3, bk1_2, bk1_3, ... ,bkz_2,bkz_3]
               
        """
        
        # X_F = CubicSpline.polynomal_feature(t,3)
        x_temp = X_F[:,1]    
        for x_k in breakpoints:
            # x_k = 2.235;
            x_k = int(x_k)
            if 0 <  x_k < X_F.shape[0]: # breakpoint should be inside the Base Region
                tf_k2 = (x_temp - x_k)**2                                  
                tf_k3 = (x_temp - x_k)**3  # we can optimize cal by moving x3 col(4t Col) to desire col and shift down untill you get desire value 

                tf_k2[0:x_k] = 0  
                tf_k3[0:x_k] = 0  
                tf_k2 = tf_k2.reshape(1,X_F.shape[0])
                tf_k3 = tf_k3.reshape(1,X_F.shape[0])                
                # print(tf_k,tf_k.shape)
                X_F = np.append(X_F,tf_k2.T,axis=1)
                X_F = np.append(X_F,tf_k3.T,axis=1)                
        return X_F        #X_FC2

    
    def x_shift_matrix(beta,k,degree=3):
        if degree !=3: # 
            print("Need to add code for other degree")
            return False        
        x_shift_matrix = np.array([[1,k,k**2,k**3],[0,1,2*k,3*k**2],[0,0,1,3*k],[0,0,0,1]], dtype='float32')
        beta =np.matmul(x_shift_matrix,beta )
        return beta

    def BetaC12_toBetaPolynomial(beta_c12,knot,continouity_type='c1', shift_origin_2_knot=False):
        # 
        # Convert Beta of C2(ao,a1,a2,a3,b3) and C1(a0,a1,a2,a3,b2,b3) to Beta Polynomial (aO,a1,a2,a3)
        #
        # convert a0 + a1 x +a2 x^2 + a3 x^3 +b2(x-xk)^2 + b3(x-xk)^3 = [1 x x^2 x^3 (x-xk)^3][a0 a1 a2 a3 b2 b3]T = X_FC12 * beta_spline.T
        # to 
        # [1 x x^2 x^3][a0_new a1_new a2_new a3_new ]T   =  X_F * beta_poly.T
    
        if len(beta_c12) < 4:
            print("Cubic Polynomial should have min 4 parameters")
            # return False
        beta_old =beta_c12[0:4]     
        b_array = beta_c12[4:]
        beta_ploynomial_list = [] 
        beta_ploynomial_list.append(beta_old)
        
        b_par_list = beta_c12[4:]
        
        if continouity_type =='c2':
            if len(b_array) != len(knots):
                print("No.of b_par should be equal to No.of breakpoints")
                # return False
            for idx in range(0, len(knots), 1):
                x_k = knots[idx]
                b3 = b_array[idx]
                beta_c =  np.array( [0,0,0,b3])
                # print(b3,x_k)
                if shift_origin_2_knot:         
                    beta_new = Polynomial1D.x_shift_matrix(beta_old,  x_k) + beta_c
                else:
                    beta_new = beta_old + Polynomial1D.x_shift_matrix(beta_c, - x_k)
                    
                beta_old = beta_new
                beta_ploynomial_list.append(beta_old)
        
        
        if continouity_type =='c1':
            if not (len(b_array) == 2* len(knots) ):
                print("No.of b_par should be equal to twice the No.of breakpoints")
                # return False
            # print(f"knotes = {knots}, b_array={b_array}")
            for idx in range(0, len(knots), 1):
                x_k = knots[idx]
                b2 = b_array[2*idx]
                b3 = b_array[2*idx+1]
                beta_c =  np.array( [0,0,b2,b3])
                # print(f"idx={idx},x_k={x_k},b2= {b2},b3={b3}")
                # print(b3,x_k)
                if shift_origin_2_knot:         
                    beta_new = Polynomial1D.x_shift_matrix(beta_old,  x_k) + beta_c
                else:
                    beta_new = beta_old + Polynomial1D.x_shift_matrix(beta_c, - x_k)
                    
                beta_old = beta_new
                beta_ploynomial_list.append(beta_old)
        return beta_ploynomial_list
    
    def predict(X_F,w):
        return np.dot(X_F, w)   # def score

    def train_ols(X_F,y):
        """y_hat =  w_0+  w_1 * x + w_2 * x^2+w_3 * x^3  + noise
                 = [ 1 x x^2 x^3 x^4 x^5 ... x^n ][ w_0 w_1 w_3 ... w_n]T  + n
                 =  X_F . beta  + n 
           y = X_F . beta + n
           
                        X_F^T . X_F . beta +X_F. n = X_F^T . y
                             beta = (X_F^T. X_F)^(-1) (X_F^T) .y 
    
   """
        xTx = np.matmul(X_F.T , X_F)
        inv_xTx = np.linalg.inv(xTx)
        xTy = np.matmul(X_F.T , y)
        beta = np.matmul(inv_xTx , xTy) # array([-3.03208795e-02,  1.34333191e+00, -1.55383039e+01,  1.13768037e+02])
        y_hat = np.matmul(X_F, beta)
        return beta, y_hat    
    
    def wls_gaussian_weight(d,sigma): 
        return 1.0 /(sigma * np.sqrt(2*np.pi)) * np.exp( -( (d)**2 /(2*sigma**2) ))

    def train_wls(X_F,y,w=None,epochs=1):   # Do iteration in program
        if w is None:
            beta_ols, y_ols = Polynomial1D.train_ols(X_F,y)
            d = y - y_ols
            w = 1 / (1+ d**2)
            # wls_gaussian_weight(d,sigma)
        # w_i = wls_gaussian_weight(d,50)

        if epochs < 1:
            print("No.of Epochs should be >= 1 ")
            epochs =1
            # return False 
        if not (X_F.shape[0] == len(y) and X_F.shape[0] == len(w)) :
            print("In cubic_wls : x,y,w should be of same lenght")
            return False
        
        for i in range(0,epochs):
            W = np.zeros((len(y), len(y)))
            np.fill_diagonal(W, w)
    
            Wx = np.matmul(W , X_F)
            xTWx = np.matmul(X_F.T , Wx)
            try:
                xTWx_inv = np.linalg.inv(xTWx)
            except np.linalg.LinAlgError:
                print("OLS has Inverse but in WLS some time there are no Inverse")
                if i ==0:
                    return beta_ols, y_ols
                else:
                    return beta_wls, y_wls
            Wy = np.matmul(W, y)
            xTWy = np.matmul(X_F.T,Wy)
            
            beta_wls = np.matmul(xTWx_inv , xTWy) # array([-3.03208795e-02,  1.34333191e+00, -1.55383039e+01,  1.13768037e+02])
            # print(beta_wls)
            y_wls =np.matmul(X_F, beta_wls)
    
            d = y -y_wls
            w = 1/(1+d**2)
            # w = Polynomial1D.wls_gaussian_weight(d,sigma)
            # print(beta_wls)
            # print(CST.cubic_equ_minmax_point(beta_wls), i)
        return beta_wls, y_wls

    def r2_score(y, y_hat):
        """ 
        SSE (Explained Sum of Squares) is the sum of the squared differences between the predicted values and the mean of the dependent variable.
    
        TSS (Total Sum of Squares) is the sum of the squared differences between the actual values and the mean of the dependent variable. 
        
        R² = 1 - (SSE / TSS)
        
        """
        sse = np.sum((np.array(y_hat)-np.array(y))**2)
        tss = np.sum((np.array(y)-np.mean(np.array(y)))**2)
        return 1 - (sse / tss ), sse, tss 

    def GradientDecent(X_F,y_true, y_pred):
        N = X_F.shape[0] # N:  is no of datapoints 
#        dw = -2 * (1/N)*np.dot(X_F.T,(y_true -y_pred  )) # batch gradient decent 
        dw = (X_F.T @(y_pred - y_true))/len(y_true) # batch gradient decent 
#        print(dw)
        return dw

    def loss_function(y_true, y_hat): 
        # y_hat = np.dot(X_F, w)
        e =  (y_hat - y_true)**2
        # print(e, e.shape)
        loss = np.mean(e)
        return loss

    def train_GradientDescent(X_F, y, batch_size, degree, epochs, lr,w=None):
        degree = X_F.shape[1] -1
        if isinstance(w, list) or isinstance(w, tuple):
            if len(w)==degree+1:
                w = np.asarray(w, dtype=np.float64).reshape(degree+1,1) 
            else:
                print("weight should have degree +1 Values ")
                return -1
        if isinstance(w, np.ndarray): 
            if w.size== degree+1 : # any vector of size 4
            # reshape any w size to 4 
                w = np.asarray(w, dtype=np.float64).reshape(degree+1,1) 
            else: 
                print(f"w size should be degree +1 {degree+1}")
                return -1
        if w is None:   # w is not given => w is None
            w = np.zeros((degree+1,1))
            # w = np.ones((degree+1,1))
            # w = [2.80000000e+01,-1.37847162e-01,3.57346810e-04,-1.31559958e-07]

        m = X_F.shape[0]
        y = y.reshape(m,1)
        losses = []
            
        for epoch in range(epochs):
            for i in range((m-1)//batch_size + 1):
                start_i = i*batch_size
                end_i = start_i + batch_size
                x_fb = X_F[start_i:end_i]
                y_b = y[start_i:end_i]
                #
                # cal y_hat
                #
                # y_hat = np.dot(X_F, w) # For one epoch   
                # y_hat_b = np.dot(x_fb, w)  # for one batch                
                y_hat_b =Polynomial1D.predict(x_fb,w)        

                #   
                # gradients w.r.t w
                # 
                # dw = CubicSpline.gradients(X_F, y, y_hat) # for each epoch
                dw = Polynomial1D.GradientDecent(x_fb, y_b, y_hat_b) # for each epoch
                if dw.shape[1] >1: # "Error"
                    print(f'epoch = {epoch},i = {i}')
#                   print('dw.shape:',dw.shape)
#                   print('x_fb.shape,y_hat_b.shape,y_b.shape:',x_fb.shape,y_hat_b.shape,y_b.shape,)
                    print(f"w ={w.T}, \ndw = {dw.T}")

                # Updating the parameters.
                w = w - lr*dw
                # print(w.T)
            # end of batch/epoch
            
            y_hat  = Polynomial1D.predict(X_F,w)
            l = Polynomial1D.loss_function(y, y_hat)
            # print(l)
            losses.append(l) # loss for each batch
        return w, losses



    # def ols_covariance(y,y_hat, X_F, error_type ='ols'):
    #     error = y - y_hat
    #     sigma_square = np.dot(error, error)/ (len(y)-2)
    #     if error_type =='ols':
    #         covariance =  sigma_square * np.linalg.inv(np.matmul(X_F.T, X_F) )
    #     else:
    #         print("Need to add wls co variance")
    #     return covariance

        
