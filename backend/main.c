#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>

#ifdef USE_MPI
#include <mpi.h>
#endif

typedef struct { int w, h; unsigned char *px; } Image;
typedef struct { float variance, edge_energy, texture; } Signals;
#ifdef USE_CUDA
extern float cuda_laplacian_energy(const unsigned char *pixels, int width, int height);
#endif

static Image read_pgm(const char *path) {
  FILE *f = fopen(path, "rb"); Image im = {0,0,NULL}; char magic[3]; int max;
  if (!f || fscanf(f, "%2s%d%d%d", magic, &im.w, &im.h, &max) != 4 || strcmp(magic,"P5") || max != 255) {
    fprintf(stderr, "Expected an 8-bit binary PGM: %s\n", path); if(f) fclose(f); return im;
  }
  fgetc(f); im.px = malloc((size_t)im.w * im.h);
  if (im.px) fread(im.px, 1, (size_t)im.w * im.h, f); fclose(f); return im;
}

static Signals extract_signals(const Image *im) {
  const int n = im->w * im->h; double sum=0, sq=0, edges=0, text=0;
  #pragma omp parallel for reduction(+:sum,sq) schedule(static)
  for(int i=0;i<n;i++){ double p=im->px[i]; sum+=p; sq+=p*p; }
  #pragma omp parallel for reduction(+:edges,text) collapse(2) schedule(static)
  for(int y=1;y<im->h-1;y++) for(int x=1;x<im->w-1;x++) {
    int i=y*im->w+x, gx=(int)im->px[i+1]-im->px[i-1], gy=(int)im->px[i+im->w]-im->px[i-im->w];
    double e=sqrt((double)gx*gx+(double)gy*gy); edges += e;
    if(e > 22 && e < 105) text += 1; /* micro-detail band: tune using validation data */
  }
  Signals s={(float)(sq/n-(sum/n)*(sum/n)), (float)(edges/n), (float)(text/n)};
  #ifdef USE_CUDA
  s.edge_energy = cuda_laplacian_energy(im->px, im->w, im->h);
  #endif
  return s;
}

static float heuristic_score(Signals s) {
  /* Demo calibration only: model inference should replace this in production. */
  float texture_risk = fmaxf(0.f, .18f-s.texture)*220.f;
  float edge_risk = fminf(45.f, fabsf(s.edge_energy-38.f)*1.1f);
  float paper_risk = fminf(25.f, fabsf(s.variance-850.f)/35.f);
  return fminf(99.f, texture_risk+edge_risk+paper_risk);
}

static void screen(const char *path, int rank) {
  Image im=read_pgm(path); if(!im.px) return; Signals s=extract_signals(&im); float risk=heuristic_score(s);
  printf("[rank %d] %s\n  verdict: %s (risk %.1f%%)\n  reasons: micro-text %.3f | edge energy %.1f | paper variance %.1f\n", rank,path,risk>60?"LIKELY COUNTERFEIT":"REVIEW / LIKELY GENUINE",risk,s.texture,s.edge_energy,s.variance);
  free(im.px);
}

int main(int argc,char **argv) {
  int rank=0, size=1;
  #ifdef USE_MPI
  MPI_Init(&argc,&argv); MPI_Comm_rank(MPI_COMM_WORLD,&rank); MPI_Comm_size(MPI_COMM_WORLD,&size);
  #endif
  if(argc<2){ if(!rank) fprintf(stderr,"Usage: %s note1.pgm [note2.pgm ...]\n",argv[0]); }
  for(int i=1;i<argc;i++) if((i-1)%size==rank) screen(argv[i],rank);
  #ifdef USE_MPI
  MPI_Finalize();
  #endif
  return argc<2;
}
