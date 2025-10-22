import math
import random
import sys
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import csv

import neat
import pygame

# Constants
WIDTH = 1920
HEIGHT = 1080

CAR_SIZE_X = 10 
CAR_SIZE_Y = 10

BORDER_COLOR = (255, 255, 255, 255) # White - Color To Crash on Hit
START_COLOR = (0, 255, 0, 255)      # Green - Colour of Start Line
START_CV2 = [0, 255, 0]             # Same as START_COLOR. Needed to use cv2.

DIRECTION = 0 
NUM_LAPS = 2 # Number of laps required before selecting best car

FILE_TYPE = ".png"

# Global variables
current_generation = 0
start = [0, 0]
start_angle = 180 # 0 for CCW, 180 for CW


class Car:

    def __init__(self):
        # Load Car Sprite and Rotate
        self.sprite = pygame.image.load('car.png').convert()
        self.sprite = pygame.transform.scale(self.sprite, (CAR_SIZE_X, CAR_SIZE_Y))
        self.rotated_sprite = self.sprite 

        self.center = [start[0], start[1]]
        self.position = [self.center[0] - CAR_SIZE_X / 2, self.center[1] - CAR_SIZE_Y / 2]
        self.previous = [0, 0]
        self.angle = start_angle
        self.speed = 0
        self.laps = 0

        self.speed_set = False
        self.radars = []
        self.drawing_radars = []
        self.alive = True
        self.distance = 0

        # --- Metrics ---
        self.time_alive = 0
        self.collisions = 0
        self.history_speed = []

        # --- Physics Parameters (NEW) ---
        self.mass = 1000              # kg - Car mass
        self.drag_coeff = 0.25        # Aerodynamic drag coefficient (typical 0.25–0.5)
        self.frontal_area = 1.5       # m² - Frontal area
        self.traction = 1.1           # Traction coefficient (0.7–1.3)
        self.air_density = 1.225      # kg/m³ - Air density
        self.instant_speed = 0.0      # Instantaneous speed (calculated)
        # ---------------------------------
        self.last_inputs = [0, 0, 0, 0, 0]

    def draw(self, screen):
        screen.blit(self.rotated_sprite, self.position)
        self.draw_radar(screen)

    def draw_radar(self, screen):
        for radar in self.radars:
            position = radar[0]
            pygame.draw.line(screen, (0, 255, 0), self.center, position, 1)
            pygame.draw.circle(screen, (0, 255, 0), position, 5)

    def check_collision(self, game_map):
        was_alive = self.alive
        self.alive = True
        for point in self.corners:
            if game_map.get_at((int(point[0]), int(point[1]))) == BORDER_COLOR:
                self.alive = False
                if was_alive:
                    self.collisions += 1
                break
            
    def check_radar(self, degree, game_map):
        length = 0
        x = int(self.center[0] + math.cos(math.radians(360 - (self.angle + degree))) * length)
        y = int(self.center[1] + math.sin(math.radians(360 - (self.angle + degree))) * length)

        while not game_map.get_at((x, y)) == BORDER_COLOR and length < 500:
            length += 1
            x = int(self.center[0] + math.cos(math.radians(360 - (self.angle + degree))) * length)
            y = int(self.center[1] + math.sin(math.radians(360 - (self.angle + degree))) * length)

        dist = int(math.sqrt((x - self.center[0])**2 + (y - self.center[1])**2))
        noise = random.uniform(-5, 5)
        self.radars.append([(x, y), max(0, dist + noise)])

    
    def update(self, game_map):
        # Set The Speed To 12 For The First Time
        if not self.speed_set:
            self.speed = 12
            self.speed_set = True
        
        self.previous = [self.position[0], self.position[1]]

        # --- Aerodynamics and Traction (NEW PHYSICS SECTION) ---
        # Calculates drag and traction effects on car’s movement
        drag_force = 0.5 * self.air_density * self.drag_coeff * self.frontal_area * (self.speed ** 2)
        traction_force = self.traction * 50.0  # Base traction force (can adjust)
        net_force = traction_force - drag_force

        # Simple physics integration
        acceleration = net_force / self.mass
        self.instant_speed = self.speed + acceleration
        self.instant_speed = max(0, self.instant_speed)  # Prevent negative speed
        self.speed = self.instant_speed
        # -------------------------------------------------------

        # Get Rotated Sprite And Move
        self.rotated_sprite = self.rotate_center(self.sprite, self.angle)
        self.position[0] += math.cos(math.radians(360 - self.angle)) * self.speed
        self.position[0] = max(self.position[0], 5)
        self.position[0] = min(self.position[0], WIDTH - 120)

        self.distance += self.speed
        
        self.position[1] += math.sin(math.radians(360 - self.angle)) * self.speed
        self.position[1] = max(self.position[1], 5)
        self.position[1] = min(self.position[1], WIDTH - 120)
        
        self.center = [int(self.position[0]) + CAR_SIZE_X / 2, int(self.position[1]) + CAR_SIZE_Y / 2]

        # Corners of the car (for collision)
        length = 0.5 * CAR_SIZE_X
        left_top = [self.center[0] + math.cos(math.radians(360 - (self.angle + 30))) * length,
                    self.center[1] + math.sin(math.radians(360 - (self.angle + 30))) * length]
        right_top = [self.center[0] + math.cos(math.radians(360 - (self.angle + 150))) * length,
                     self.center[1] + math.sin(math.radians(360 - (self.angle + 150))) * length]
        left_bottom = [self.center[0] + math.cos(math.radians(360 - (self.angle + 210))) * length,
                       self.center[1] + math.sin(math.radians(360 - (self.angle + 210))) * length]
        right_bottom = [self.center[0] + math.cos(math.radians(360 - (self.angle + 330))) * length,
                        self.center[1] + math.sin(math.radians(360 - (self.angle + 330))) * length]
        self.corners = [left_top, right_top, left_bottom, right_bottom]

        self.check_collision(game_map)
        self.get_laps(game_map)
        self.radars.clear()

        for d in range(-90, 120, 45):
            self.check_radar(d, game_map)

        if self.alive:
            self.time_alive += 1
            self.history_speed.append(self.speed)

        if random.random() < 0.01:
            print(id(self.last_inputs))


    def get_data(self):
        inputs = []
        for radar in self.radars[:5]:
            inputs.append(radar[1] / 30)
        while len(inputs) < 5:
            inputs.append(0)

        # --- Suavitzat sense compartir dades ---
        if not hasattr(self, "last_inputs"):
            self.last_inputs = inputs.copy()  # primer cop, copia

        alpha = 0.3
        for i in range(5):
            self.last_inputs[i] = alpha * self.last_inputs[i] + (1 - alpha) * inputs[i]

        return self.last_inputs.copy()

    def control(self, output):
        accel = output[0]
        brake = output[1]
        left = output[2]
        right = output[3]

        if accel > 0.5:
            self.speed += 0.5
        if brake > 0.5:
            self.speed -= 0.5
        if left > 0.5:
            self.angle += 5
        if right > 0.5:
            self.angle -= 5

        self.speed = max(0, min(self.speed, 10))

    def is_alive(self):
        return self.alive

    def get_reward(self):
        self.distance += self.speed
        return self.distance * 0.1 + self.speed * 0.5 - abs(math.sin(math.radians(self.angle))) * 0.2


    def rotate_center(self, image, angle):
        rectangle = image.get_rect()
        rotated_image = pygame.transform.rotate(image, angle)
        rotated_rectangle = rectangle.copy()
        rotated_rectangle.center = rotated_image.get_rect().center
        rotated_image = rotated_image.subsurface(rotated_rectangle).copy()
        return rotated_image

    def get_laps(self, game_map):
        xmin = int(min(self.position[0], self.previous[0]))
        xmax = int(max(self.position[0], self.previous[0]))
        ymin = int(min(self.position[1], self.previous[1]))
        ymax = int(max(self.position[1], self.previous[1]))
        for i in range(xmin, xmax + 1):
            for j in range(ymin, ymax + 1):
                if game_map.get_at((i, j)) == START_COLOR:
                    self.laps += 1
                    return self.laps
        return self.laps

    def get_avg_speed(self):
        if len(self.history_speed) == 0:
            return 0.0
        return sum(self.history_speed) / len(self.history_speed)

    def get_survival_time(self):
        return self.time_alive / 60.0


def save_best_of_generation(genomes, cars, generation):
    if not genomes or not cars:
        return

    best_index = max(range(len(genomes)), key=lambda i: genomes[i][1].fitness)
    best_car = cars[best_index]

    with open("results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Generacio", "Distancia", "TempsSupervivencia(s)", "VelocitatMitjana", "Collisions"])
        writer.writerow([
            generation,
            round(best_car.distance, 2),
            round(best_car.get_survival_time(), 2),
            round(best_car.get_avg_speed(), 2),
            best_car.collisions
        ])

    print(f"[INFO] Saved best car of generation {generation} -> results.csv")


def run_simulation(genomes, config):
    nets = []
    cars = []

    max_laps = 0
    best_car = None

    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT), pygame.RESIZABLE)

    for i, g in genomes:
        net = neat.nn.FeedForwardNetwork.create(g, config)
        nets.append(net)
        g.fitness = 0
        cars.append(Car())
    
    clock = pygame.time.Clock()
    generation_font = pygame.font.SysFont("Arial", 30)
    alive_font = pygame.font.SysFont("Arial", 20)
    game_map = pygame.image.load(name).convert()
    game_map = pygame.transform.scale(game_map, (WIDTH, HEIGHT))

    global current_generation
    current_generation += 1

    while True:
        best_car = None
        max_laps = 0
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                sys.exit(0)
            
        for i, car in enumerate(cars):
            output = nets[i].activate(car.get_data())
            car.control(output)
            choice = output.index(max(output))
            if choice == 0:
                car.angle += 10
            elif choice == 1:
                car.angle -= 10
            elif (choice == 2) & (car.speed > 4):
                car.speed -= 1
            else:
                car.speed += 1
        
        still_alive = 0
        for i, car in enumerate(cars):
            if car.is_alive():
                still_alive += 1
                car.update(game_map)
                genomes[i][1].fitness += car.get_reward()

                if car.laps == NUM_LAPS:
                    max_laps = car.laps
                    best_car = car
        
        if still_alive == 0:
            if current_generation == 100:
                save_best_of_generation(genomes, cars, current_generation)
            break

        elif max_laps == NUM_LAPS:
            if current_generation == 100:
                save_best_of_generation(genomes, cars, current_generation)
            break

        screen.blit(game_map, (0, 0))
        for car in cars:
            if car.is_alive():
                car.draw(screen)
        
        text = generation_font.render("Generation: " + str(current_generation), True, (0,0,0))
        text_rect = text.get_rect(center=(screen.get_width()/2, screen.get_height()/2))
        screen.blit(text, text_rect)

        text = alive_font.render("Still Alive: " + str(still_alive), True, (0, 0, 0))
        text_rect = text.get_rect(center=(screen.get_width()/2, screen.get_height()/2+40))
        screen.blit(text, text_rect)
    
        pygame.display.flip()
        clock.tick(60)


if __name__ == "__main__":

    while 1:
        name = input("Enter name of map file here: ")
        if name.endswith(FILE_TYPE):
            try:
                im = cv2.imread(name)
                plt.imshow(im)
            except TypeError:
                print("File not found, ensure that file is in the same folder as program")
            else:
                break
        else:
            print("Ensure file is type", FILE_TYPE, "and name ends with", FILE_TYPE)

    Y, X = np.where(np.all(im == START_CV2, axis = 2))
    start=[float((X[0]+X[-1])/2),float((Y[0]+Y[-1])/2)]

    if X[0] != X[-1]:
        if (Y[0] == Y[-1]):
            start_angle = 90
        else:
            start_angle = math.degrees(math.atan2(X[0]-X[-1],Y[0]-Y[-1])) + DIRECTION
                
    config_path = "./config.txt"
    config = neat.config.Config(neat.DefaultGenome,
                                neat.DefaultReproduction,
                                neat.DefaultSpeciesSet,
                                neat.DefaultStagnation,
                                config_path)

    population = neat.Population(config)
    population.add_reporter(neat.StdOutReporter(True))
    stats = neat.StatisticsReporter()
    population.add_reporter(stats)
    
    population.run(run_simulation, 100)
