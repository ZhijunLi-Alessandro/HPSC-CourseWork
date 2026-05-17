CC = gcc
MPICC = mpicc
CFLAGS = -O3 -Wall -I./include
LIBS = -lblas -lm

SRC_DIR = src
OBJ_DIR = build
BIN_DIR = bin

# SRCS = $(wildcard $(SRC_DIR)/*.c)
SRCS1 = $(SRC_DIR)/mut_performance.c \
		$(SRC_DIR)/matmul.c \
		$(SRC_DIR)/utils.c
OBJS1 = $(patsubst $(SRC_DIR)/%.c, $(OBJ_DIR)/%.o, $(SRCS1))
TARGET1 = $(BIN_DIR)/mut_performance

SRC2 = $(SRC_DIR)/pi_mc.c
TARGET2_SERIAL = $(BIN_DIR)/pi_serial
TARGET2_MPI = $(BIN_DIR)/pi_mpi

all: $(TARGET1) $(TARGET2_SERIAL) $(TARGET2_MPI)

$(TARGET1): $(OBJS1)
	@mkdir -p $(BIN_DIR)
	$(CC) $(OBJS1) -o $@ $(LIBS)

$(TARGET2_SERIAL): $(SRC2)
	@mkdir -p $(BIN_DIR)
	$(CC) $(CFLAGS) $< -o $@ $(LIBS)

$(TARGET2_MPI): $(SRC2)
	@mkdir -p $(BIN_DIR)
	$(MPICC) $(CFLAGS) -DUSE_MPI $< -o $@ $(LIBS)

$(OBJ_DIR)/%.o: $(SRC_DIR)/%.c
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(OBJ_DIR) $(BIN_DIR)