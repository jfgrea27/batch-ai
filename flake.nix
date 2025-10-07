{
  description = "A flake to Batch AI";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-25.05";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs =
    {
      self,
      nixpkgs,
      flake-utils,
      ...
    }:
    flake-utils.lib.eachDefaultSystem (
      system:
      let
        pkgs = import nixpkgs {
          inherit system;
        };
        gccLib = pkgs.stdenv.cc.cc.lib;
      in
      {
        devShell = pkgs.mkShell {
          packages = with pkgs; [
            git
            python311
            # numpy
            zlib
            openblas
            stdenv.cc.cc.lib
            # build
            gccLib  
            just
          ];
        shellHook = ''
          export LD_LIBRARY_PATH=${pkgs.zlib}/lib:${pkgs.openblas}/lib:${gccLib}/lib:$LD_LIBRARY_PATH
        '';
        };
      }
    );
}
