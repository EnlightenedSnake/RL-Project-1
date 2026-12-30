import pygame

pygame.init()
screen = pygame.display.set_mode((800,600))
pygame.display.set_caption("My first pygame")
clock = pygame.time.Clock()

player = pygame.Rect(375,325, 50,50) # (x,y,width,height)
floor = pygame.Rect(100,400,600,100)

dt = 0
player_pos = pygame.math.Vector2(player.center)
x_power = 50
y_power = 300
y_vel = 0
gravity = -5
isOnFloor = True

# Main game loop
running = True
while running:
    # An event handler for when user closes window
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    # Input + Game logic
    keys = pygame.key.get_pressed()
    move = pygame.math.Vector2(
        (keys[pygame.K_RIGHT] or keys[pygame.K_d]) - (keys[pygame.K_LEFT] or keys[pygame.K_a]),
        (keys[pygame.K_DOWN] or keys[pygame.K_s]) - (keys[pygame.K_UP] or keys[pygame.K_w])
    )
    # Check if x-movement causes clipping, and if so make player not clip by snapping player to side of floor
    player_pos.x += move.x * x_power * dt
    player.x = round(player_pos.x)
    if player.colliderect(floor):
        if move.x > 0:
            player.right = floor.left
        elif move.x < 0:
            player.left = floor.right
        player_pos.x = player.x

    # Check if y-movement causses clipping, if so set it to the bounds of the floor
    y_vel += (int(isOnFloor) * move.y * y_power - gravity) * dt # Find current y velocity
    if move.y < 0 and isOnFloor: 
        isOnFloor = False
    player_pos.y += y_vel
    player.y = round(player_pos.y)
    if player.colliderect(floor):
        if y_vel > 0:
            player.bottom = floor.top
            isOnFloor = True
            y_vel = 0
        elif y_vel < 0:
            player.top = floor.bottom
        player_pos.y = player.y




    # Update display section
    screen.fill((30,30,30)) # Make background gray
    pygame.draw.rect(screen, (255,0,0), player) # Display player as the color red (255,0,0)
    pygame.draw.rect(screen, (50,50,50), floor) # Display floor as color (50,50,50)

    # update display + cap fps at 60
    pygame.display.flip()
    dt = clock.tick(60) / 1000.0

# clean up and exit
pygame.quit()