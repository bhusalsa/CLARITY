import cv2
import numpy as np

def detect_card(image_path):
    # 1. Load the image
    img = cv2.imread(image_path)
    orig = img.copy()
    
    # 2. Pre-process: Grayscale, Blur, and Edge Detection
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 30, 150)
    
    # 3. Find contours
    contours, _ = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Sort contours by size and keep the largest ones
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
    
    card_contour = None
    for c in contours:
        # Approximate the contour perimeter
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        
        # A card will have 4 corner points
        #if len(approx) == 4:
        if True:
            card_contour = approx
            break

    if card_contour is not None:
        # Draw a bounding box around the detected card
        cv2.drawContours(img, [card_contour], -1, (0, 255, 0), 3)
        print("Card successfully detected!")
        
        # Display the result
        cv2.imshow("Detected Card", edged)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print("No card detected. Try a higher contrast background.")



def find_card(filename):
    img = cv2.imread(filename)

    # get img shape
    hh, ww = img.shape[:2]

    # apply median filter to image to smooth background
    median = cv2.medianBlur(img, 21)

    # threshold on the white color of cards 
    low = (70,70,70)
    high = (200,200,200)
    thresh = cv2.inRange(median, low, high)

    # apply morphology close to remove black regions inside the cards that touch the border
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT , (31,31))
    morph = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    # get external contours
    contours = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = contours[0] if len(contours) == 2 else contours[1]

    cntr_img = img.copy()
    i = 1
    for c in contours:
        # get area of contour and filter out small contours
        area = cv2.contourArea(c)
        if area < 5000:
            continue
        
        # get bounding box of contour then
        # filter out horizontal regions as the cards are more vertical than horizontal
        x,y,w,h = cv2.boundingRect(c)
        aspect = h/w
        if aspect < 1:
            continue
            
        # draw contours on copy of input
        cv2.drawContours(cntr_img,[c],0,(255,0,0),4)
    #cv2.drawContours(img, [card_contour], -1, (0, 255, 0), 3)
    print("Card successfully detected!")
            
            # Display the result
    #cv2.imshow("Detected Card", cntr_img)
    #cv2.waitKey(0)
    #cv2.destroyAllWindows()
    
    # show images
    cv2.imshow('thresh', thresh)
    cv2.imshow('morph', morph)
    cv2.imshow('contours', cntr_img)
    cv2.waitKey(0)

# Run the function
#detect_card("test_photos/image2.png")
find_card("test_photos/image3.png")