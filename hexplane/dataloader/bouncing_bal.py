#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Oct 25 16:12:38 2023

@author: zhehu123
"""

import numpy as np
from scipy.ndimage import rotate




def projection_generator(v, nums_angle):
    # Perform the 3D Radon transform
    step = len(v)
    theta = np.linspace(0., 180., nums_angle, endpoint=False)
    sinogram = np.zeros((step, len(theta), v.shape[1], v.shape[2]))
    diff = np.zeros((step, len(theta), v.shape[1], v.shape[2]))
    for s in range(step):
        for i, angle in enumerate(theta):
            
            rotated_volume = rotate(v[s], angle, axes=(0, 2), reshape=False)
            sinogram[s, i, :, :] = np.sum(rotated_volume, axis=0)
            sinogram = np.where(sinogram<0.1,0,sinogram)
            diff[s, i, :, :] = (np.abs(np.fft.fftshift(np.fft.fft2(sinogram[s, i, :, :]))))**2
            
    return sinogram,diff

def bouncing_ball(matrix, ball_radius, ball_center,speed):
    downward_movement = True
    time = matrix.shape[0]
    size = matrix.shape[1]
    for t in range(time):
        # 创建一个空的球体
        ball = matrix[t]
        
        if downward_movement:
            # 在向下运动时，更新球体的位置
            new_center = (ball_center[0], ball_center[1], ball_center[2] + speed)
            if new_center[2] + ball_radius/2 > 40:
                downward_movement = False  # 到达底部后反向运动
        else:
            # 在向上运动时，更新球体的位置
            new_center = (ball_center[0], ball_center[1], ball_center[2] - speed)
            if new_center[2] -ball_radius/2 <24:
                downward_movement = True  # 到达顶部后反向运动
        
        # 在新位置创建球体
        for x in range(64):
            for y in range(64):
                for z in range(64):
                    distance = np.sqrt((x - new_center[0])**2 + (y - new_center[1])**2 + (z - new_center[2])**2)
                    if distance <= ball_radius:
                        ball[x, y, z] = 1
        
        # 更新球体的位置和中心
        ball_center = new_center
        matrix[t] = ball
    return matrix
        

    
    
    
    
    
if __name__ == '__main__':
# 创建一个30x64x64x64的初始矩阵
    matrix = np.zeros((20, 64, 64, 64))
    
    matrix = bouncing_ball(matrix, 4, (24,38,24),4)
    matrix = bouncing_ball(matrix, 6, (38,24,24),3)
    matrix = bouncing_ball(matrix, 5, (24,24,35),3.5)

    sinogram, diff = projection_generator(matrix, 24)
    
    # 保存四维矩阵到文件（这里使用NumPy的np.save函数）
    
    np.save('/data/staff/tomograms/users/zhehu/pixelnerf/dataset/bouncing_ball.npy', matrix)
    np.save('/data/staff/tomograms/users/zhehu/pixelnerf/dataset/bouncing_ball_sinogram.npy', sinogram)
    np.save('/data/staff/tomograms/users/zhehu/pixelnerf/dataset/bouncing_ball_diff.npy', diff)  
