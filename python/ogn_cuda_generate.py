#!/usr/bin/env python3

import argparse
import json

parser = argparse.ArgumentParser(description='get signatures from ogn file')
parser.add_argument('ogn_files', type=str, nargs='*', help='ogn files')
args = parser.parse_args()


def main():
    for ogn_file in args.ogn_files:
        cpp_code = get_cpp_code_for(ogn_file)
        print(cpp_code)


def get_cpp_code_for(ogn_file):
    db = get_db(ogn_file)
    ogn_name = get_ogn_name(ogn_file)
    print(ogn_name)
    code = fr"""
// Copyright (c) 2020-2021, NVIDIA CORPORATION. All rights reserved.
//
// NVIDIA CORPORATION and its licensors retain all intellectual property
// and proprietary rights in and to this software, related documentation
// and any modifications thereto.  Any use, reproduction, disclosure or
// distribution of this software and related documentation without an express
// license agreement from NVIDIA CORPORATION is strictly prohibited.
//

#include <carb/profiler/Profile.h>

#include <{ogn_name}Database.h>


extern "C" void magnetGPU(inputs::active_t active,
                          inputs::points_t points,
                          inputs::weights_t weight,
                          inputs::transform_of_deformer_t transformOfDeformer,
                          inputs::transform_of_reference_t transformOfReference,
                          inputs::transform_of_mesh_t transformOfMesh,
                          state::transform_t transform,
                          outputs::points_t outputPoints,
                          size_t numPoints,
                          size_t numWeights);


using namespace omni::graph::core;

class {ogn_name}
{{
public:
    static bool compute({ogn_name}Database& db)
    {{
        CARB_PROFILE_ZONE(1, "{ogn_name}::compute");

        db.outputs.points.resize(db.inputs.points.size());

        magnetGPU(db.inputs.active(),
                  db.inputs.points(),
                  db.inputs.weights(),
                  db.inputs.transform_of_deformer(),
                  db.inputs.transform_of_reference(),
                  db.inputs.transform_of_mesh(),
                  db.state.transform(),
                  db.outputs.points(),
                  db.inputs.points.size(),
                  db.inputs.weights.size());
        return true;
    }}
}};

REGISTER_OGN_NODE()
"""
    print(code)


def get_db(ogn_file):
    with open(ogn_file) as fp:
        text = fp.read()
        db = json.loads(text)
    return db


def get_ogn_name(ogn_file):
    print(ogn_file)
    name = ogn_file.split('/')[-1]
    name = name.replace('.ogn', '')
    return name


def capitalize(word):
    return word[0].upper() + word[1:]


def decapitalize(word):
    return word[0].lower() + word[1:]



main()
