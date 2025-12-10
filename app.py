import cv2
import mediapipe as mp
import numpy as np
import time

def main():
    # Initialize MediaPipe Selfie Segmentation
    mp_selfie_segmentation = mp.solutions.selfie_segmentation
    segmentation = mp_selfie_segmentation.SelfieSegmentation(model_selection=1)

    cap = cv2.VideoCapture(0)
    
    # Initialize a black canvas
    canvas = None
    window_name = 'Neon Body Outline'

    print("Press 'q' inside the window to quit.")

    try:
        while cap.isOpened():
            success, image = cap.read()
            if not success:
                print("Ignoring empty camera frame.")
                continue

            # 1. Flip image for mirror effect
            image = cv2.flip(image, 1)

            # Initialize canvas on first frame
            if canvas is None:
                h, w, _ = image.shape
                canvas = np.zeros((h, w, 3), dtype=np.uint8)

            # 2. Process Segmentation
            image.flags.writeable = False
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = segmentation.process(image_rgb)
            image.flags.writeable = True

            # Create binary mask
            if results.segmentation_mask is not None:
                binary_mask = (results.segmentation_mask > 0.5).astype(np.uint8) * 255
                # Smooth the mask
                binary_mask = cv2.GaussianBlur(binary_mask, (5, 5), 0)
                # Find contours
                contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                # 3. Create the "Fade" effect for trails
                canvas = cv2.addWeighted(canvas, 0.85, np.zeros_like(canvas), 0.15, 0)

                # 4. Calculate Rainbow Color based on time
                hue = int(time.time() * 50) % 180 
                color_hsv = np.uint8([[[hue, 255, 255]]])
                color_bgr = cv2.cvtColor(color_hsv, cv2.COLOR_HSV2BGR)[0][0]
                color_tuple = (int(color_bgr[0]), int(color_bgr[1]), int(color_bgr[2]))

                # 5. Draw the new contour
                cv2.drawContours(canvas, contours, -1, color_tuple, 3)

            # Show the result
            cv2.imshow(window_name, canvas)

            # Exit logic
            key = cv2.waitKey(5) & 0xFF
            if key == ord('q'):
                break
            
            # Check if window was closed by clicking 'X'
            # (WND_PROP_VISIBLE returns < 1 if closed)
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break

    except KeyboardInterrupt:
        print("\nProgram interrupted by user.")
    finally:
        # Clean up safely
        print("Cleaning up...")
        cap.release()
        cv2.destroyAllWindows()
        segmentation.close()

if __name__ == "__main__":
    main()