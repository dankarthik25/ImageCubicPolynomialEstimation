import numpy as np

def gaussian_weight(d,sigma): 
    return 1.0 /(sigma * np.sqrt(2*np.pi)) * np.exp( -( (d)**2 /(2*sigma**2) ))

# gaussian_weight(d,1)

def cubic_ols(x,y):
# Ordinary Least Square : Cubic Ploynmial Regression
#
# y_ols(x) = beta[0] * x^3 + beta[1] * x^2 + beta[2] * x + beta[3] + error
#
    if len(x) != len(y)  :
        print("In cubic_ols : x,y should be of same lenght")
        return False
    else:
        X_v = np.ones((len(x),4))
        X_v[:,2] =x
        X_v[:,1] = X_v[:,2]**2
        X_v[:,0] = X_v[:,2]**3
        xTx = np.matmul(X_v.T , X_v)
        inv_xTx = np.linalg.inv(xTx)
        xTy = np.matmul(X_v.T , y)
        beta = np.matmul(inv_xTx , xTy) # array([-3.03208795e-02,  1.34333191e+00, -1.55383039e+01,  1.13768037e+02])
        y_hat = np.matmul(X_v, beta)
        return beta, y_hat    
        # return beta_new
# beta, y_hat = cubic_equ_ols(x=[0,380,1779,1999],y=[28,20,173,129.5])   
# 

def cubic_wls(x,y,w=None,iteration=1):
# Weight Least Square : Cubic Ploynmial Regression
#    
# y_ols(x) = beta[0] * x^3 + beta[1] * x^2 + beta[2] * x + beta[3] + error
#     
    if w is None:
        beta_ols, y_ols = cubic_ols(x,y)
        d = y - y_ols
        w = 1 / (1+ d**2)

    if not (len(x) == len(y) and len(x) == len(w)) :
        print("In cubic_wls : x,y,w should be of same lenght")
        return False
    else:        
        X_v = np.ones((len(x),4))
        X_v[:,2] =x
        X_v[:,1] = X_v[:,2]**2
        X_v[:,0] = X_v[:,2]**3
        # w_i = gaussian_weight(d,50)
        W = np.zeros((len(y), len(y)))
        np.fill_diagonal(W, w)
        # print(W)
        Wx = np.matmul(W , X_v)
        xTWx = np.matmul(X_v.T , Wx)
        xTWx_inv = np.linalg.inv(xTWx)
        Wy = np.matmul(W, y)
        xTWy = np.matmul(X_v.T,Wy)
        
        beta_wls = np.matmul(xTWx_inv , xTWy) # array([-3.03208795e-02,  1.34333191e+00, -1.55383039e+01,  1.13768037e+02])
        # print(beta_wls)
        y_wls =np.matmul(X_v, beta_wls)
        return beta_wls, y_wls

# beta_ols, y_ols = cubic_equ_ols(x=[0,380,1779,1999],y=[28,20,173,129.5])   
# d = y - y_ols
# w= 1 / (1+ d**2)
# # w = gaussian_weight(d,10) 
# beta_wls, y_wls =cubic_wls(x,y,w)   
# d = y - y_wls
# w_wls = 1 / (1+ d**2)    

def cubic_equ_minmax_point(beta):
# y_ols(x) = beta[0] * x^3 + beta[1] * x^2 + beta[2] * x + beta[3] + error    
    if beta[0] ==0:
        print("co efficient of x**3 is zero")
        return False
    else:
        slope_change_point = - beta[1]/(3*beta[0])
        # slope_change_point
        width =beta[1]**2 - 3 * beta[0]*beta[2]
        if width > 0:
            x_min = slope_change_point -    abs(np.sqrt(width)/(3*beta[0]))
            x_max = slope_change_point +    abs(np.sqrt(width)/(3*beta[0]))
        else:
            x_min = None
            x_max = None

        return slope_change_point, x_min, x_max

def SplitRegion(slope_change_point,len_x):
    priority_flag = False
    
    if 0 <= slope_change_point < len_x:
        slope_change_point = round(slope_change_point)
        range1 = [(0, slope_change_point),(slope_change_point, len_x-1)]
        if slope_change_point < len_x -1 - slope_change_point: 
            # len of segment on right is larger than left
            priority_flag = True
    else:
        range1 = [(0, len_x-1)]    
    return range1, priority_flag


