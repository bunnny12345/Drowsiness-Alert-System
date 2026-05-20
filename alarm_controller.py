import pygame

class AlarmController:
    def __init__(self, sound_file="AlarmTone.mp3"):
        pygame.mixer.init()
        self.sound_file = sound_file

    def play(self):
        if not pygame.mixer.get_busy():
            pygame.mixer.music.load(self.sound_file)
            pygame.mixer.music.play(-1)

    def stop(self):
        if pygame.mixer.get_busy():
            pygame.mixer.music.stop()
