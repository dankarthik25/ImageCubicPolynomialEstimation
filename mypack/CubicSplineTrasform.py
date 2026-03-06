import matplotlib.pyplot as plt 
import numpy as np
from mypack import Polynomial1D

class CST : 
    """ Cubic Spline Trasform """
    def __int__():
        pass
    def create_block_index_range_list(No_of_blocks,len_signal,block_width=None):
        """ given len of signal and no of blocks it will create 
            1. what should be the width of block ? and 
            2. Block Regions: Array consisting of starting and ending point of block"""
        
        if No_of_blocks < 1:
            print("No of blocks should be greater than 0 and integer")
        
        if not block_width:
            block_width = int(len_signal/No_of_blocks)
        else:
            No_of_blocks = int(len_signal/block_width)
        # print(No_of_blocks, block_width)    
        block_regions = []
        start_point = 0
        knots = []
        for i in range(No_of_blocks):
            # start_point 
#            end_point = start_point + (block_width -1)
            end_point = start_point + (block_width )
            block_regions.append( [start_point, end_point])
            # print(start_point, end_point)
#            start_point = end_point +1
            start_point = end_point

            knots.append(start_point)
        # print(block_regions)
        del knots[-1]
#        if end_point != len_signal-1 :
        if end_point != len_signal-1 :
            block_regions[-1][1] = len_signal
#            if (len_signal-1 - end_point) < block_width/4:
#                block_regions[-1][1] = len_signal-1
#            else:
#                knots.append(end_point+1)
#                block_regions.append( [end_point+1, len_signal-1])
#        # print(block_regions)
        return block_width, block_regions,knots
        
    def cubic_equ_minmax_point(w, index_max,index_min =0): # index_max = len(y)-1
        if len(w) !=4:
            print("Need 4 parameter to Find Min/Max Points")
            return False
            """y_hat =  w_0+  w_1 * x + w_2 * x^2+w_3 * x^3 
                x_F = [ 1 x x^2 x^3 x^4 x^5 ... x^n ] """    
        beta = w[::-1]
                # y_ols(x) = beta[0] * x^3 + beta[1] * x^2 + beta[2] * x + beta[3] + error    
        if beta[0] ==0:
            print("co efficient of x**3 is zero")
            return False
        else:
            slope_change_point = - beta[1]/(3*beta[0])
            # slope_change_point
            width =beta[1]**2 - 3 * beta[0]*beta[2]
            if width > 0:
                x_min = int(slope_change_point -    abs(np.sqrt(width)/(3*beta[0])))
                x_max = int(slope_change_point +    abs(np.sqrt(width)/(3*beta[0])))
                slope_change_point = int(slope_change_point)
                if (x_min < index_min) or (x_min > index_max):
                    x_min = None
                if (x_max < index_min) or (x_max > index_max):
                    x_max = None
            else:
                x_min = None
                x_max = None
            if (slope_change_point < index_min) or (slope_change_point > index_max):
                slope_change_point = None
                
            # print(x_min,slope_change_point, x_max)
                
            return x_min,slope_change_point, x_max            
    def blockParamters(block_regions,beta_list,y,y_ols):
        if not( len(block_regions) == len(beta_list) ):
            print("Error the no.of blocks should be equal to no.of beta")
        e_ols = np.zeros_like(y)
        Block_parameters = []
        for idx  in range(0,len(block_regions)):
            blockRange = block_regions[idx]
            beta = beta_list[idx]
            y_start_point = blockRange[0]
            y_end_point = blockRange[1]  
            # TODO: beta             
            temp = dict()
            x_min,slope_change_point, x_max = CST.cubic_equ_minmax_point(beta,index_max=y_end_point,index_min=y_start_point)
            temp['range'] = blockRange
            temp['beta'] = beta
            temp['x_min'] = None; temp['slope_change_point'] = None; temp['x_max'] = None;         
            if x_min:
                temp['x_min'] = int(x_min) #+ blockRange[0]
            if slope_change_point:   
                temp['slope_change_point'] = int(slope_change_point) # + blockRange[0]
            if x_max:
                temp ['x_max'] = int(x_max) #+ blockRange[0]    
            temp['r2_score'], _ , _ = Polynomial1D.r2_score(y[blockRange[0]:blockRange[1]],y_ols[blockRange[0]:blockRange[1]])
            e_ols[blockRange[0]:blockRange[1]] = y[blockRange[0]:blockRange[1]] - y_ols[blockRange[0]:blockRange[1]]    
            # print(temp)
            Block_parameters.append(temp)
        ess = np.sum(e_ols**2)
        tss = np.sum((y - np.mean(y))**2)
        r2_score = 1 - ess/tss
        return Block_parameters, e_ols, r2_score

    def blockwise_polynomialEstimate(block_regions,X_F,y,method='ols',padding = False):
        e_ols = np.zeros_like(y)
        Block_parameters = []
        for blockRange in block_regions:
            x_start_point = 0
            x_end_point = blockRange[1]  - blockRange[0]

            y_start_point = blockRange[0]
            y_end_point = blockRange[1]  
            if padding:
                #  Note: we have tested padding of w/4,w/2 but there is no difference in output
                padding_width = int((block_regions[0][1] - block_regions[0][0])/2)
                if y_start_point > block_regions[0][0]:
                    y_start_point = y_start_point - padding_width
                if y_end_point < block_regions[-1][0]:
                    y_end_point = y_end_point  + padding_width # if update y_end_point outside len(y) then need to update
                    if y_end_point > block_regions[-1][1]:
                        y_end_point = block_regions[-1][1]
                        # print("Padding Error")
                print(y_start_point,y_end_point, y_end_point - y_start_point)
                x_end_point = y_end_point - y_start_point  

            # print(x_start_point)
            
            if method == 'ols':
                beta, y_ols = Polynomial1D.train_ols(X_F[x_start_point:x_end_point],y[y_start_point:y_end_point])
            elif method == "wls" :
                beta, y_ols = Polynomial1D.train_wls(X_F[x_start_point:x_end_point],y[y_start_point:y_end_point],epochs=20)  
            else: 
                print("method must be either 'ols' or 'wls' TODO: add ANN,..etc")
                return False

            if padding:
                k = padding_width
                x_shift_matrix = np.array([[1,k,k**2,k**3],[0,1,2*k,3*k**2],[0,0,1,3*k],[0,0,0,1]], dtype='float32')
                beta =np.matmul(x_shift_matrix,beta )
                y_ols = Polynomial1D.predict(X_F[0:blockRange[1]- blockRange[0]],beta)
                
            x_min,slope_change_point, x_max = CST.cubic_equ_minmax_point(beta,index_max=x_end_point)
            # print(x_min,slope_change_point, x_max)
            temp = dict()    
            temp['range'] = blockRange
            temp['beta'] = beta
            temp['x_min'] = None; temp['slope_change_point'] = None; temp['x_max'] = None; 
        
            if x_min:
                temp['x_min'] = int(x_min) + blockRange[0]
            if slope_change_point:   
                temp['slope_change_point'] = int(slope_change_point)  + blockRange[0]
            if x_max:
                temp ['x_max'] = int(x_max) + blockRange[0]
            temp['r2_score'], _ , _ = Polynomial1D.r2_score(y[blockRange[0]:blockRange[1]],y_ols)
            e_ols[blockRange[0]:blockRange[1]] = y[blockRange[0]:blockRange[1]] - y_ols    
            # print(temp)
            Block_parameters.append(temp)
        ess = np.sum(e_ols**2)
        tss = np.sum((y - np.mean(y))**2)
        r2_score = 1 - ess/tss
        return Block_parameters, e_ols, r2_score


    
    def plot_blockEstimate(Block_parameters,y,y_ols,e_ols,r2_score=None, title=None,savefig_name=None):
        x = np.linspace(0, len(y)-1 , len(y)) 
        if title:
            plt.title(f" Block Regions & Dyamic Block width "),
        ax1 = plt.subplot(2,1,1)
        plt.plot(x,y, label =f'y')  
        
        for idx in range(0,len(Block_parameters)):
            blockRange = Block_parameters[idx]['range']
            x_max = Block_parameters[idx]['x_max'];x_min = Block_parameters[idx]['x_min'];
            slope_change_point = Block_parameters[idx]['slope_change_point']
            if x_max:
                plt.plot(x_max, y[x_max]-20, '^', c = 'green')
            if x_min:
                plt.plot( x_min, y[x_min]-20, 'v', c = 'red')
            if slope_change_point:
                plt.vlines(x =slope_change_point, ymin = min(y), ymax = y[slope_change_point]+30, colors='blue')    
            plt.plot(x[blockRange[0]:blockRange[1]],y_ols[blockRange[0]:blockRange[1]] )
            plt.vlines(blockRange[0],min(y),max(y),  colors = (0.25, 0.25, 0.25, 0.5),linestyles = ( "dashed"))
        
        
        plt.legend(loc="upper left")
        
        ax2 = plt.subplot(2,1,2, sharex = ax1)
        # d = y - Polynomial1D.predict(X_F,beta_ols)
        
        # if method == 'ols':
        plt.plot(e_ols, label =f'Error, r2   = {r2_score}')
        # elif method == 'wls':
            # plt.plot(e_ols, label =f'Error, r2 wls  = {r2_score}')    
            
        plt.legend(loc="upper left")
        if savefig_name:
            plt.savefig(savefig_name)  
