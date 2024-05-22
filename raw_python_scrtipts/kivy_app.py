from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.label import Label
from kivy.uix.textinput import TextInput
from kivy.uix.button import Button
import pandas as pd
import backend

class MyApp(App):
    def build(self):
        layout = BoxLayout(orientation='vertical', padding=60, spacing=20)

        # Drowsy Time label and input
        drowsy_label = Label(text='Drowsy Time!')
        layout.add_widget(drowsy_label)

        self.drowsy_input = TextInput(hint_text='Seconds')
        layout.add_widget(self.drowsy_input)

        # Login button
        login_button = Button(text='Enter')
        login_button.bind(on_press=self.login)
        layout.add_widget(login_button)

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
        layout.add_widget(eye_layout)

        # Start button
        start_button = Button(text='Start')
        start_button.bind(on_press=self.run_backend)
        layout.add_widget(start_button)

        return layout

    def login(self, instance):
        d_time = self.drowsy_input.text
        print(f"Updated Drowsy Time!: {d_time}")
        df = pd.read_csv("var_Values_D.csv")
        df.loc[1, "Value"] = d_time
        df.to_csv("var_Values_D.csv", index=False)
        print(df)

    #def save_and_run(self, instance):
    #    number = self.drowsy_input.text
    #    eye = self.get_selected_eye()
    #    if number.isdigit() and eye:
    #        self.store_data(number, eye)
    #        self.run_backend()
    #        self.drowsy_input.text = ''  # Clear the input field after saving
    #    else:
    #        print('Invalid input or eye not selected')

    def store_data(self, eye):
        df = pd.read_csv("var_Values_D.csv")
        eye_mapping = {'Left': 0, 'Right': 1, 'Both': 2}
        eye_value = eye_mapping.get(eye, -1)
        df.loc[0, "Value"] = eye_value

        #d_time = number
        #print(f"Updated Drowsy Time!: {d_time}")
        #df.loc[1, "Value"] = d_time

        df.to_csv("var_Values_D.csv", index=False)
        #print("Left Eye button clicked")
        print(df)

    def run_backend(self, instance):
        backend.class_function()

