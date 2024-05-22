import cv2
import os
import csv
import time
import pygame
import numpy as np
import asyncio
import pandas as pd
import tensorflow as tf
from kivy.app import App
from kivy.clock import Clock
from datetime import datetime
from kivy.uix.label import Label
from kivy.uix.popup import Popup
from kivy.uix.image import Image
from kivy.uix.button import Button
from kivy.uix.textinput import TextInput
from kivy.uix.boxlayout import BoxLayout
from kivy.graphics.texture import Texture
import winsdk.windows.devices.geolocation as wdg


class FaceEyeDetectionApp(App):
    def build(self):
        main_layout = BoxLayout(orientation='vertical')

        # Drowsy Time label and input
        drowsy_label = Label(text='Drowsy Time!')
        main_layout.add_widget(drowsy_label)

        self.drowsy_input = TextInput(hint_text='Seconds')
        main_layout.add_widget(self.drowsy_input)

        # Login button
        login_button = Button(text='Enter')
        login_button.bind(on_press=self.login)
        main_layout.add_widget(login_button)

        # Eye buttons
        eye_layout = BoxLayout(orientation='horizontal', spacing=20)

        left_eye_button = Button(text='Left Eye')
        left_eye_button.bind(on_press=lambda instance: self.store_data('Left'))

        right_eye_button = Button(text='Right Eye')
        right_eye_button.bind(on_press=lambda instance: self.store_data('Right'))

        both_eyes_button = Button(text='Both Eyes')
        both_eyes_button.bind(on_press=lambda instance: self.store_data('Both'))

        eye_layout.add_widget(left_eye_button)
        eye_layout.add_widget(right_eye_button)
        eye_layout.add_widget(both_eyes_button)
        main_layout.add_widget(eye_layout)

        # Start button
        start_button = Button(text='Start')
        start_button.bind(on_press=self.open_camera_popup)
        main_layout.add_widget(start_button)

        return main_layout

    def login(self, instance):
        d_time = self.drowsy_input.text
        print(f"Updated Drowsy Time!: {d_time}")
        df = pd.read_csv("var_values.csv")
        df.loc[1, "Value"] = d_time
        df.to_csv("var_values.csv", index=False)
        print(df)

    def store_data(self, eye):
        df = pd.read_csv("var_values.csv")
        eye_mapping = {'Left': 0, 'Right': 1, 'Both': 2}
        eye_value = eye_mapping.get(eye, -1)
        df.loc[0, "Value"] = eye_value
        df.to_csv("var_values.csv", index=False)
        print(df)

    async def getCords(self):
        locator = wdg.Geolocator()
        pos = await locator.get_geoposition_async()
        return [pos.coordinate.latitude, pos.coordinate.longitude]

    def getlocation(self):
        try:
            return asyncio.run(self.getCords())
        except PermissionError:
            print("Error")

    def entry_exists(self, filename, data_entry):
        try:
            with open(filename, mode='r') as file:
                reader = csv.reader(file)
                for row in reader:
                    # Check if the data_entry exists in any row (ignoring the timestamp)
                    if data_entry in row:
                        return True
        except FileNotFoundError:
            # If the file does not exist, the entry does not exist either
            return False
        return False

    def entry_of_coordinate(self, file_name, data_entry):
        if self.entry_exists(file_name, data_entry):
            self.reminder.play()

        else:
            with open(file_name, mode='a', newline='') as file:
                writer = csv.writer(file)
                current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                data_time = [current_time, data_entry]
                writer.writerow(data_time)


    def open_camera_popup(self, instance):
        self.camera_popup = Popup(title='Camera Feed', size_hint=(1, 0.8))

        popup_layout = BoxLayout(orientation='vertical')
        self.img1 = Image()
        popup_layout.add_widget(self.img1)

        close_button = Button(text="Close Camera", size_hint=(1, 0.1))
        close_button.bind(on_press=self.close_camera)
        popup_layout.add_widget(close_button)

        self.camera_popup.add_widget(popup_layout)
        self.camera_popup.open()

        self.run_backend()

    def run_backend(self):
        self.start_camera()

    def start_camera(self):
        self.model = tf.lite.Interpreter('lite_model.tflite')
        self.model.allocate_tensors()

        self.input_details = self.model.get_input_details()
        self.output_details = self.model.get_output_details()

        self.faceCascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
        self.eyeCascade = cv2.CascadeClassifier('haarcascade_eye.xml')

        pygame.init()
        self.allert_sound = pygame.mixer.Sound("alarm_2.mp3")
        self.reminder = pygame.mixer.Sound("car_alarm.mp3")


        self.closed_retrain_output = 'captured_frames/closed'
        self.open_retrain_output = 'captured_frames/open'
        if not os.path.exists(self.closed_retrain_output):
            os.makedirs(self.closed_retrain_output)
        if not os.path.exists(self.open_retrain_output):
            os.makedirs(self.open_retrain_output)

        self.vid = cv2.VideoCapture(0)
        if not self.vid.isOpened():
            raise IOError("Can't detect the camera")

        self.frame_number = 0
        self.start_time = time.time()

        Clock.schedule_interval(self.update, 1.0 / 30.0)  # 30 FPS

        with open("var_values.csv") as file_obj:
            reader = csv.DictReader(file_obj)

            # Print headers to debug
            headers = reader.fieldnames
            print(f"CSV Headers: {headers}")

            for row in reader:
                headers = reader.fieldnames
                print(f"CSV Headers: {headers}")
                parameter_name = row.get('Variable Name')
                value = row.get('Value')
                if parameter_name == 'DrowsiTime':
                    self.eye_Counter = int(float(value))
                elif parameter_name == 'SelectEye':
                    self.index = int(float(value))

    def update(self, dt):
        ret, frame = self.vid.read()
        if not ret:
            return

        data_loc = self.getlocation()
        csv_file = "coordinate_entry_with_timestamp.csv"
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        text = cv2.FONT_HERSHEY_SIMPLEX
        faces = self.faceCascade.detectMultiScale(gray, 1.1, 4)

        if self.entry_exists(csv_file, data_loc):
            print("Allert!! WARNING Zone")
            self.reminder.play()

        for (x, y, w, h) in faces:
            roi_gray = gray[y:y + h, x:x + w]
            roi_color = frame[y:y + h, x:x + w]

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            eyes = self.eyeCascade.detectMultiScale(roi_gray)

            if len(eyes) == 0:
                outPut = "Eye Not Found!"
                print("Eye not found!!")
            elif len(eyes) > 0:
                left_eye = eyes[0]
                right_eye = eyes[1] if len(eyes) > 1 else None

                if self.index == 0:
                    (ex, ey, ew, eh) = left_eye
                    eyes_roi = roi_color[ey: ey + eh, ex:ex + ew]
                    cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (255, 0, 0), 2)
                elif self.index == 1:
                    (ex, ey, ew, eh) = right_eye if right_eye is not None else left_eye
                    eyes_roi = roi_color[ey: ey + eh, ex:ex + ew]
                    cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (255, 0, 0), 2)
                elif self.index == 2:
                    for (ex, ey, ew, eh) in eyes:
                        eyes_roi = roi_color[ey: ey + eh, ex:ex + ew]
                        cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (255, 0, 0), 2)

                resize_img = cv2.resize(eyes_roi, (224, 224))
                final_img = np.expand_dims(resize_img, axis=0)
                final_pic = final_img / 255.0
                final_pic_float32 = final_pic.astype(np.float32)
                self.model.set_tensor(self.input_details[0]['index'], final_pic_float32)
                self.model.invoke()
                prediction = self.model.get_tensor(self.output_details[0]['index'])

                if prediction > 0.5:
                    filename = os.path.join(self.open_retrain_output, f'frame_{self.frame_number}.jpg')
                    capture = cv2.imwrite(filename, eyes_roi)
                    self.frame_number += 1
                    if capture:
                        print(f"Frame saved successfully as {filename}.")
                    else:
                        print(f"Error: Failed to save frame as {filename}.")
                    outPut = "Open Eye "
                    x1, y1, w1, h1 = 0, 0, 180, 75
                    cv2.rectangle(frame, (x1, y1), (x1 + w1, y1 + h1), (0, 0, 0), -1)
                    cv2.putText(frame, 'Active', (x1 + int(w1 / 10), y1 + int(h1 / 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                (0, 255, 0), 2)
                    self.start_time = time.time()
                else:
                    filename = os.path.join(self.closed_retrain_output, f'frame_{self.frame_number}.jpg')
                    capture = cv2.imwrite(filename, eyes_roi)
                    self.frame_number += 1
                    if capture:
                        print(f"Frame saved successfully as {filename}.")
                    else:
                        print(f"Error: Failed to save frame as {filename}.")
                    outPut = "Closed Eye"
                    x1, y1, w1, h1 = 0, 0, 180, 75
                    cv2.rectangle(frame, (x1, y1), (x1 + w1, y1 + h1), (0, 0, 0), -1)
                    cv2.putText(frame, 'Active', (x1 + int(w1 / 10), y1 + int(h1 / 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                (0, 255, 0), 2)
                    if int(time.time() - self.start_time) >= self.eye_Counter:
                        x1, y1, w1, h1 = 0, 0, 180, 75
                        cv2.rectangle(frame, (x1, y1), (x1 + w1, y1 + h1), (0, 0, 0), -1)
                        cv2.putText(frame, 'Sleep Alert!!', (x1 + int(w1 / 10), y1 + int(h1 / 2)),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.7, (0, 255, 0), 2)
                        self.allert_sound.play()
                        self.entry_of_coordinate(csv_file, data_loc)
                        print(data_loc)

                cv2.putText(frame, outPut, (10, 65), text, 1, (255, 0, 0), 2, cv2.LINE_4)

        frame_rgba = cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA)
        buf1 = cv2.flip(frame_rgba, 0)
        buf = buf1.tobytes()
        image_texture = Texture.create(size=(frame_rgba.shape[1], frame_rgba.shape[0]), colorfmt='rgba')
        image_texture.blit_buffer(buf, colorfmt='rgba', bufferfmt='ubyte')
        self.img1.texture = image_texture

    def close_camera(self, instance):
        self.vid.release()
        cv2.destroyAllWindows()
        self.camera_popup.dismiss()
        #App.get_running_app().stop()


if __name__ == '__main__':
    FaceEyeDetectionApp().run()
