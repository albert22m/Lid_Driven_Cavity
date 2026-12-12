FC      = gfortran

# make              -> debug build (slow, with runtime checks)
# make MODE=release -> optimized build
#   -ffp-contract=off disables fused multiply-add so results do not depend on
#   the CPU; -march=native tunes the binary to this machine (not portable).
ifeq ($(MODE),release)
    FFLAGS = -O3 -march=native -ffp-contract=off -Wall -Wextra -Wconversion-extra
else
    FFLAGS = -g -O0 -Wall -Wextra -Wconversion-extra -fcheck=all -fbacktrace
endif

SRC     = src
OBJ     = obj
MOD     = mod
OUT     = output
TARGET  = cavity

OBJECTS = $(OBJ)/parameters.o \
          $(OBJ)/variables.o \
          $(OBJ)/boundary.o \
          $(OBJ)/output.o \
          $(OBJ)/rhs.o \
          $(OBJ)/time_integration.o \
          $(OBJ)/pressure.o \
          $(OBJ)/main.o

all: $(TARGET)

$(TARGET): $(OBJECTS) | $(OUT)
	$(FC) $(FFLAGS) -o $@ $^

$(OBJ) $(MOD) $(OUT):
	mkdir -p $@

# these modules use parameters
$(OBJ)/variables.o $(OBJ)/boundary.o $(OBJ)/output.o $(OBJ)/rhs.o $(OBJ)/pressure.o: $(OBJ)/parameters.o

# time_integration uses parameters and rhs
$(OBJ)/time_integration.o: $(OBJ)/parameters.o $(OBJ)/rhs.o

# compile any src/NAME.f90 into obj/NAME.o
$(OBJ)/%.o: $(SRC)/%.f90 | $(OBJ) $(MOD)
	$(FC) $(FFLAGS) -J$(MOD) -I$(MOD) -c $< -o $@

# main.f90 lives in the top directory and uses the parameters module
$(OBJ)/main.o: main.f90 $(OBJ)/parameters.o $(OBJ)/variables.o $(OBJ)/boundary.o $(OBJ)/output.o $(OBJ)/time_integration.o $(OBJ)/pressure.o | $(OBJ) $(MOD)
	$(FC) $(FFLAGS) -J$(MOD) -I$(MOD) -c $< -o $@

# note: clean also removes output/ (fields and images)
clean:
	rm -rf $(OBJ) $(MOD) $(TARGET) $(OUT)

.PHONY: all clean
