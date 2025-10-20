import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt


def region_of_interest(img,vertices):
    mask = np.zeros_like(img)
    #channel_count = img.shape[2]
    match_mask_color = 255
    cv.fillPoly(mask,vertices,match_mask_color)
    masked_image = cv.bitwise_and(img,mask)
    return masked_image

def draw_the_lines(img, lines):
    img = np.copy(img)

    # Create a blank (black) image for drawing the lines
    blank_image = np.zeros((img.shape[0], img.shape[1], 3), dtype=np.uint8)

    # Check and draw each detected line segment
    for line in lines:
        for x1, y1, x2, y2 in line:
            cv.line(blank_image, (x1, y1), (x2, y2), (0, 255, 0), thickness=3)

    # Blend the line image with the original frame
    img = cv.addWeighted(img, 0.8, blank_image, 1, 0.0)
    return img


img = cv.imread('solidWhiteRight.jpg')
#grey = cv.cvtColor(img,cv.COLOR_BGR2GRAY)


def process(img):
    # Get the dimensions of the image
    height = img.shape[0]
    width = img.shape[1]

    # Define the polygonal region of interest (trapezoid)
    region_of_interest_vertices = [
        (50, height),
        (width/2 - 100, height/2 + 50),
        (width/2 + 100, height/2 + 50),
        (width - 50, height)
    ]

    grey_img = cv.cvtColor(img,cv .COLOR_RGB2GRAY)
    canny_img = cv.Canny(grey_img,40,150)
    cv.imshow('edge',canny_img)

    # Keep only the region of interest
    cropped_image = region_of_interest(canny_img, np.array([region_of_interest_vertices],np.int32))

    # Detect line segments in the cropped image using Hough Transform
    lines = cv.HoughLinesP(cropped_image, 3, np.pi/180, 50,lines = np.array([]), minLineLength=100, maxLineGap=150)

    # Draw the detected lines on top of the original image
    image_with_lines = draw_the_lines(img,lines)
    return image_with_lines

cap = cv.VideoCapture('road vid.mp4')

while (cap.isOpened()):
    ret, frame = cap.read()
    if not ret:
        print("End of video or cannot read the frame.")
        break
    frame = process(frame)
    frame = cv.resize(frame, (640, 360))
    cv.imshow('frame',frame)
    if cv.waitKey(1) & 0XFF == ord('8'):
        break
cap.release()
cv.destroyAllWindows()